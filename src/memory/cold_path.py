from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from typing import Any, Literal, TypedDict
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.core.config import CognitiveConfig, LLMConfig, MemoryConfig
from src.memory.embedder import OnixEmbedder
from src.memory.guard import (
    EntityType,
    GuardedMutationResult,
    LoopType,
    MemoryGuardEngine,
    ProfileCategory,
    normalize_text,
)
from src.memory.temporal import TemporalResolver, parse_utc_iso, to_utc_iso
from src.memory.vault import (
    CandidateMemoryNode,
    ConversationTurnRecord,
    MemoryNodeStatus,
    MemoryNodeType,
    OnixVault,
)

logger = logging.getLogger(__name__)

_BARE_CONFIRMATION_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|ok|okay|alright|go ahead|do that|please do)(?:\s+onix)?[\s.!?,]*$",
    re.IGNORECASE,
)

_PURE_QUESTION_PREFIX_RE = re.compile(
    r"^\s*(?:who|what|when|where|why|how|did|do|does|can|could|would|should|is|are|was|were|have|has|had|tell me|list|show|check|remind)\b",
    re.IGNORECASE,
)


def _is_pure_query_or_command(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.endswith("?"):
        return True
    if _PURE_QUESTION_PREFIX_RE.match(stripped) and not re.search(
        r"\b(?:cancel|cancelled|canceled|not going|won't|will not|changed my mind|instead|actually|decided)\b",
        stripped,
        re.IGNORECASE,
    ):
        return True
    return False


def _is_entity_grounded_in_turn(
    canonical_name: str,
    alias: str | None,
    raw_user_message: str,
    resolved_user_message: str,
) -> bool:
    haystack = normalize_text(f"{raw_user_message} {resolved_user_message}")
    candidates = [canonical_name]
    if alias:
        candidates.append(alias)

    for cand in candidates:
        norm_cand = normalize_text(cand)
        if not norm_cand:
            continue
        if norm_cand in haystack:
            return True
        tokens = [t for t in re.findall(r"[a-z0-9]+", norm_cand) if len(t) >= 3]
        if tokens and any(
            re.search(rf"\b{re.escape(tok)}\b", haystack) for tok in tokens
        ):
            return True
    return False


class ExtractedProfileItem(BaseModel):
    category: ProfileCategory
    fact_key: str
    fact_value: str
    is_explicit_correction: bool = False
    is_venting: bool = False
    is_sarcastic_or_hypothetical: bool = False


class ExtractedEntityItem(BaseModel):
    canonical_name: str
    entity_type: EntityType
    attribute_key: str | None = None
    attribute_value: str | None = None
    event_date: str | None = None
    alias: str | None = None
    has_sufficient_context: bool = True
    sentiment_polarity: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"] = "NEUTRAL"
    is_explicit_correction: bool = False


class ExtractedOpenLoopItem(BaseModel):
    description: str
    loop_type: LoopType = "REMINDER"
    due_at_utc: str | None = None
    priority: int = Field(default=2, ge=1, le=3)
    is_explicit_user_request: bool = False


class NewMemoryNodeProposal(BaseModel):
    statement: str = Field(
        ...,
        description="Self-contained statement of the plan, commitment, exclusive stance, preference, or biographical fact.",
    )
    node_type: MemoryNodeType = Field(
        default="FACT",
        description="PLAN (scheduled activity/trip/movie), COMMITMENT (promise/task), EXCLUSIVE_STANCE (mutually exclusive state like staying home), PREFERENCE, or FACT.",
    )
    target_date_expression: str | None = Field(
        default=None,
        description="Date expression if bound to a specific day (e.g. 'today', 'tomorrow', '26th November'), else null.",
    )


class NodeTransitionDecision(BaseModel):
    target_node_id: str = Field(
        ...,
        description="Exact node_id from Candidate Active Memory Nodes.",
    )
    relation: Literal[
        "ADDITIVE", "REINFORCES", "CONTRADICTS", "COMPLETES", "UNRELATED"
    ] = Field(
        ...,
        description=(
            "CONTRADICTS if Latest User Message cancels, reverses, replaces, or is mutually exclusive with the candidate node; "
            "COMPLETES if user finished the planned activity; REINFORCES if confirming/repeating the same active plan; ADDITIVE/UNRELATED otherwise."
        ),
    )
    new_status: MemoryNodeStatus = Field(
        default="ACTIVE",
        description="CANCELLED if dropped/reversed without replacement; SUPERSEDED if replaced by a new plan; COMPLETED if finished; ACTIVE if unchanged.",
    )
    reason: str = Field(default="")


class ColdPathExtractionPayload(BaseModel):
    resolved_user_message: str = Field(
        ...,
        description=(
            "Latest User Message with pronouns resolved ONLY from Immediate Recent Turns. "
            "NEVER insert the user's real name; keep user references in first-person ('I', 'me', 'my')."
        ),
    )
    has_unresolved_ambiguous_pronoun: bool = False
    ambiguous_pronoun_token: str | None = None
    resolved_prior_clarification: bool = False
    profile_updates: list[ExtractedProfileItem] = Field(default_factory=list)
    entities: list[ExtractedEntityItem] = Field(default_factory=list)
    open_loops: list[ExtractedOpenLoopItem] = Field(default_factory=list)
    new_memory_nodes: list[NewMemoryNodeProposal] = Field(default_factory=list)
    node_transitions: list[NodeTransitionDecision] = Field(default_factory=list)
    worth_proactive_followup: bool = False
    proactive_question_or_remark: str | None = None


class LoopDuplicateAdjudication(BaseModel):
    matching_existing_id: str | None = None


@dataclass(frozen=True, slots=True)
class ProactiveInsight:
    episode_id: str
    message: str
    triggered_by_node_id: str | None = None


@dataclass(frozen=True, slots=True)
class ColdPathTurnReport:
    episode_id: str
    user_turn_id: int
    assistant_turn_id: int
    resolved_user_message: str
    mutation_results: list[GuardedMutationResult] = field(default_factory=list)
    pending_clarifications: list[str] = field(default_factory=list)
    proactive_insight: ProactiveInsight | None = None


class ColdPathGraphState(TypedDict, total=False):
    raw_user_message: str
    assistant_response: str
    hot_path_tools_called: list[str]
    ref_utc: datetime
    local_iso: str
    local_date: str
    time_bucket: Literal["LATE_NIGHT", "MORNING", "AFTERNOON", "EVENING"]
    now_utc_iso: str
    episode_id: str
    immediate_turns: list[tuple[str, str]]
    candidate_nodes: list[CandidateMemoryNode]
    skip_llm_judge: bool
    payload: ColdPathExtractionPayload
    user_turn_id: int
    asst_turn_id: int
    mutation_results: list[GuardedMutationResult]
    clarifications: list[str]
    proactive_insight: ProactiveInsight | None


_EXTRACTION_SYSTEM_PROMPT = """You are ONIX's deterministic bi-temporal memory, entity, and semantic conflict engine.
Analyze `Latest User Message` against `Candidate Active Memory Nodes` and extract all structured memory updates.

STRICT BOUNDARY RULES:
1. READ-ONLY CONTEXT BOUNDARY (NO CROSS-TURN BLEED):
   - `Immediate Recent Turns` and `Assistant Reply Given` are READ-ONLY pronoun resolution context.
   - NEVER re-extract entities, preferences, or plans mentioned only in `Immediate Recent Turns` or `Assistant Reply Given`.
2. ASSISTANT IDENTITY:
   - You are "ONIX". Vocative greetings ("ONIX") are NEVER entities. Never write the user's real name; keep user references in first person ("I", "me", "my").
3. COREFERENCE & CLARIFICATION RESOLUTION:
   - Resolve third-person pronouns ("he", "she", "him", "her", "they", "them") in `Latest User Message` ONLY if the referent was explicitly named in the same turn or immediately preceding turn on the same topic.
   - If no matching referent exists, leave the pronoun untouched and set `has_unresolved_ambiguous_pronoun = true` with `ambiguous_pronoun_token`. Never flag dummy subjects ("it", "there").
   - When `Latest User Message` identifies a previously unanchored referent, set `resolved_prior_clarification = true` and emit that resolved referent into `entities`.
4. ENTITIES, PREFERENCES & OPEN LOOPS (CURRENT TURN ONLY):
   - Extract concrete people, projects, places, or systems into `entities` (`attribute_key` = `contribution`, `liked_trait`, `domain`, `relation`, `role`, `description`, or `negative_note`). If a person is named with zero action/role/relationship clue, set `has_sufficient_context = false`.
   - Extract user preferences/identity facts into `profile_updates` (`favorite_cricketer`, `favorite_place`, `primary_language`, `father_name`, etc.). Mark frustrated outbursts with `is_venting = true` or `sentiment_polarity = "NEGATIVE"`.
   - Extract `open_loops` (`is_explicit_user_request = true`) ONLY when the user explicitly schedules a cross-session real-world reminder or deadline in `Latest User Message`.
5. BI-TEMPORAL MEMORY NODES (`new_memory_nodes`):
   - Extract durable plans (`PLAN`), commitments (`COMMITMENT`), mutually exclusive stances (`EXCLUSIVE_STANCE`: e.g. "I am staying home all day today"), preferences (`PREFERENCE`), and biographical facts (`FACT`: e.g. "My father's name is Rajesh").
   - Set `target_date_expression` whenever the plan or stance applies to a specific day ("today", "tomorrow", "26th November").
6. PAIRWISE SEMANTIC CONFLICT JUDGE (`node_transitions`):
   - Compare every item in `Candidate Active Memory Nodes` against `Latest User Message`:
     * **Implicit Mutual Exclusion:** Candidate plans going out (park/movie/trip) on date D, and user says they are staying home all day on date D -> `relation="CONTRADICTS"`, `new_status="CANCELLED"`.
     * **Explicit / Coreferential Cancellation:** Candidate is an active plan (e.g. Doomsday movie) and user says "The plan is cancelled" or "We dropped it" -> `relation="CONTRADICTS"`, `new_status="CANCELLED"`.
     * **Replacement:** User replaces an old plan with a new one -> `relation="CONTRADICTS"`, `new_status="SUPERSEDED"` AND emit the new plan in `new_memory_nodes`.
     * **Completion:** User reports finishing the planned activity -> `relation="COMPLETES"`, `new_status="COMPLETED"`.
     * **Reinforcement:** User repeats or confirms an already active plan -> `relation="REINFORCES"`, `new_status="ACTIVE"`.
7. PROACTIVE INSIGHT (`worth_proactive_followup`):
   - Set `worth_proactive_followup = true` ONLY when `CONTRADICTS` fires on a meaningful plan/commitment and write one concise, natural JARVIS-style check-in (`proactive_question_or_remark`) addressing the user as "Sir" without database jargon.
8. Return valid JSON matching the schema."""


class CognitiveColdPath:
    """LangGraph-orchestrated background memory, bi-temporal lifecycle, and proactive conflict detector."""

    def __init__(
        self,
        *,
        vault: OnixVault,
        embedder: OnixEmbedder,
        temporal: TemporalResolver,
        guard: MemoryGuardEngine,
        llm_cfg: LLMConfig,
        memory_cfg: MemoryConfig,
        cognitive_cfg: CognitiveConfig,
        structured_extractor: Any | None = None,
        hot_path_active_event: asyncio.Event | None = None,
        proactive_queue: asyncio.Queue[ProactiveInsight] | None = None,
    ) -> None:
        self._vault = vault
        self._embedder = embedder
        self._temporal = temporal
        self._guard = guard
        self._mem_cfg = memory_cfg
        self._cog_cfg = cognitive_cfg
        self._tz = ZoneInfo(memory_cfg.timezone)
        self._hot_path_active = hot_path_active_event
        self._proactive_queue = proactive_queue
        self._loop_adjudicator: Any | None = None

        if structured_extractor is not None:
            self._extractor = structured_extractor
        else:
            base_llm = ChatOllama(
                base_url=llm_cfg.host,
                model=llm_cfg.model,
                temperature=0.0,
                reasoning=False,
                timeout=llm_cfg.timeout_seconds,
            )
            self._extractor = base_llm.with_structured_output(ColdPathExtractionPayload)
            self._loop_adjudicator = base_llm.with_structured_output(
                LoopDuplicateAdjudication
            )
            self._guard.set_semantic_duplicate_checker(
                self._adjudicate_semantic_loop_duplicate
            )

        self._graph = self._compile_graph()

    def _resolve_local_target_date(
        self, expression: str, ref_utc: datetime
    ) -> str | None:
        due_utc = self._temporal.resolve_due_timestamp(expression, now_utc=ref_utc)
        if not due_utc:
            return None
        return parse_utc_iso(due_utc).astimezone(self._tz).date().isoformat()

    def _compile_graph(self) -> Any:
        builder = StateGraph(ColdPathGraphState)
        builder.add_node("archive_and_retrieve", self._node_archive_and_retrieve)
        builder.add_node("pairwise_judge", self._node_pairwise_judge)
        builder.add_node(
            "vault_transition_and_emit", self._node_vault_transition_and_emit
        )

        builder.add_edge(START, "archive_and_retrieve")
        builder.add_conditional_edges(
            "archive_and_retrieve",
            self._route_after_archive,
            {
                "judge": "pairwise_judge",
                "skip": END,
            },
        )
        builder.add_edge("pairwise_judge", "vault_transition_and_emit")
        builder.add_edge("vault_transition_and_emit", END)
        return builder.compile()

    @staticmethod
    def _route_after_archive(state: ColdPathGraphState) -> Literal["judge", "skip"]:
        return "skip" if state.get("skip_llm_judge", False) else "judge"

    async def _node_archive_and_retrieve(
        self, state: ColdPathGraphState
    ) -> dict[str, Any]:
        raw_user = state["raw_user_message"]
        assistant_reply = state["assistant_response"]
        ref_utc = state["ref_utc"]
        ctx = self._temporal.current_context(ref_utc)
        episode_id = await self._temporal.resolve_or_create_episode_id(
            self._vault, ref_utc
        )

        user_blob = await self._embedder.embed_passage(raw_user.strip())
        asst_blob = await self._embedder.embed_passage(assistant_reply.strip())

        user_turn_id = await self._vault.insert_conversation_turn(
            ConversationTurnRecord(
                episode_id=episode_id,
                role="user",
                raw_content=raw_user,
                resolved_content=raw_user.strip(),
                timestamp_utc=ctx.now_utc,
                local_date=ctx.local_date,
                time_bucket=ctx.time_bucket,
                embedding_blob=user_blob,
            )
        )
        asst_turn_id = await self._vault.insert_conversation_turn(
            ConversationTurnRecord(
                episode_id=episode_id,
                role="assistant",
                raw_content=assistant_reply,
                resolved_content=assistant_reply.strip(),
                timestamp_utc=ctx.now_utc,
                local_date=ctx.local_date,
                time_bucket=ctx.time_bucket,
                embedding_blob=asst_blob,
            )
        )

        if _is_pure_query_or_command(raw_user):
            return {
                "episode_id": episode_id,
                "local_iso": ctx.local_iso,
                "local_date": ctx.local_date,
                "time_bucket": ctx.time_bucket,
                "now_utc_iso": ctx.now_utc,
                "user_turn_id": user_turn_id,
                "asst_turn_id": asst_turn_id,
                "skip_llm_judge": True,
                "payload": ColdPathExtractionPayload(
                    resolved_user_message=raw_user.strip()
                ),
            }

        immediate_turns = await self._fetch_immediate_turns(ref_utc)
        query_blob = await self._embedder.embed_query(raw_user.strip())
        mentioned_date = self._resolve_local_target_date(raw_user, ref_utc)

        candidates = await self._vault.retrieve_candidate_memory_nodes(
            query_blob=query_blob,
            target_local_date=ctx.local_date,
            mentioned_target_date=mentioned_date,
        )

        return {
            "episode_id": episode_id,
            "local_iso": ctx.local_iso,
            "local_date": ctx.local_date,
            "time_bucket": ctx.time_bucket,
            "now_utc_iso": ctx.now_utc,
            "user_turn_id": user_turn_id,
            "asst_turn_id": asst_turn_id,
            "immediate_turns": immediate_turns,
            "candidate_nodes": candidates,
            "skip_llm_judge": False,
        }

    async def _node_pairwise_judge(
        self, state: ColdPathGraphState
    ) -> dict[str, Any]:
        if self._hot_path_active is not None:
            while self._hot_path_active.is_set():
                await asyncio.sleep(0.05)

        payload = await self._run_structured_extraction(
            raw_user_message=state["raw_user_message"],
            assistant_response=state["assistant_response"],
            immediate_turns=state.get("immediate_turns", []),
            candidate_nodes=state.get("candidate_nodes", []),
            current_local_iso=state["local_iso"],
            current_local_date=state["local_date"],
        )
        return {"payload": payload}

    async def _node_vault_transition_and_emit(
        self, state: ColdPathGraphState
    ) -> dict[str, Any]:
        payload = state["payload"]
        raw_user_message = state["raw_user_message"]
        ref_utc = state["ref_utc"]
        now_utc_iso = state["now_utc_iso"]
        episode_id = state["episode_id"]
        user_turn_id = state["user_turn_id"]
        hot_path_tools_called = state.get("hot_path_tools_called", [])
        candidate_nodes = state.get("candidate_nodes", [])

        resolved_user = payload.resolved_user_message.strip() or raw_user_message.strip()
        if resolved_user != raw_user_message.strip():
            patched_blob = await self._embedder.embed_passage(resolved_user)
            await self._vault.patch_conversation_turn_content(
                row_id=user_turn_id,
                new_resolved_content=resolved_user,
                new_embedding_blob=patched_blob,
            )

        mutation_results: list[GuardedMutationResult] = []
        clarifications: list[str] = []

        if payload.has_unresolved_ambiguous_pronoun:
            pronoun = payload.ambiguous_pronoun_token or "someone"
            q_text = await self._guard.record_unanchored_pronoun_clarification(
                pronoun=pronoun,
                now_utc=ref_utc,
            )
            clarifications.append(q_text)
        elif payload.resolved_prior_clarification and payload.entities:
            resolved_count = await self._guard.resolve_all_open_pronoun_clarifications(
                now_utc=ref_utc
            )
            if resolved_count > 0:
                await self._patch_prior_unresolved_turn(
                    episode_id=episode_id,
                    current_user_turn_id=user_turn_id,
                    resolved_entity_name=payload.entities[0].canonical_name.strip(),
                )

        reinforced_ids = {
            t.target_node_id
            for t in payload.node_transitions
            if t.relation == "REINFORCES"
        }

        # 1. Insert new bi-temporal memory nodes with duplicate protection
        inserted_node_ids: list[str] = []
        for node_prop in payload.new_memory_nodes:
            clean_stmt = node_prop.statement.strip()
            if not clean_stmt:
                continue
            target_date_str: str | None = (
                self._resolve_local_target_date(
                    node_prop.target_date_expression, ref_utc
                )
                if node_prop.target_date_expression
                else None
            )

            is_duplicate = False
            for existing in candidate_nodes:
                if existing.node_id in reinforced_ids:
                    is_duplicate = True
                    break
                if existing.target_date == target_date_str:
                    sim = SequenceMatcher(
                        None,
                        normalize_text(existing.statement),
                        normalize_text(clean_stmt),
                    ).ratio()
                    if sim >= 0.85:
                        is_duplicate = True
                        break
            if is_duplicate:
                continue

            node_blob = await self._embedder.embed_passage(clean_stmt)
            nid = await self._vault.insert_memory_node(
                statement=clean_stmt,
                node_type=node_prop.node_type,
                target_date=target_date_str,
                created_at_utc=now_utc_iso,
                embedding_blob=node_blob,
                source_episode_id=episode_id,
            )
            inserted_node_ids.append(nid)

        # 2. Apply bi-temporal lifecycle transitions (ACTIVE -> CANCELLED / SUPERSEDED / COMPLETED)
        valid_candidate_ids = {c.node_id for c in candidate_nodes}
        contradicted_node_id: str | None = None
        for trans in payload.node_transitions:
            if trans.target_node_id not in valid_candidate_ids:
                continue
            if trans.new_status in ("CANCELLED", "SUPERSEDED", "COMPLETED"):
                superseding_id = (
                    inserted_node_ids[0]
                    if trans.new_status == "SUPERSEDED" and inserted_node_ids
                    else None
                )
                transitioned = await self._vault.transition_memory_node_status(
                    node_id=trans.target_node_id,
                    new_status=trans.new_status,
                    updated_at_utc=now_utc_iso,
                    superseded_by_node_id=superseding_id,
                )
                if transitioned and trans.relation == "CONTRADICTS":
                    contradicted_node_id = trans.target_node_id

        # 3. Apply guarded profile, entity, and open-loop writes
        for p_item in payload.profile_updates:
            res = await self._guard.upsert_profile_fact(
                category=p_item.category,
                fact_key=p_item.fact_key,
                fact_value=p_item.fact_value,
                source_episode_id=episode_id,
                is_explicit_correction=p_item.is_explicit_correction,
                is_venting=p_item.is_venting,
                is_sarcastic_or_hypothetical=p_item.is_sarcastic_or_hypothetical,
                now_utc=ref_utc,
            )
            mutation_results.append(res)
            if res.clarification_prompt:
                clarifications.append(res.clarification_prompt)

        for e_item in payload.entities:
            if e_item.canonical_name.strip().lower() == "onix":
                continue
            if not _is_entity_grounded_in_turn(
                e_item.canonical_name,
                e_item.alias,
                raw_user_message,
                resolved_user,
            ):
                continue
            res = await self._guard.upsert_entity_and_attribute(
                canonical_name=e_item.canonical_name,
                entity_type=e_item.entity_type,
                attribute_key=e_item.attribute_key,
                attribute_value=e_item.attribute_value,
                event_date=e_item.event_date,
                alias=e_item.alias,
                has_sufficient_context=e_item.has_sufficient_context,
                sentiment_polarity=e_item.sentiment_polarity,
                is_explicit_correction=e_item.is_explicit_correction,
                source_episode_id=episode_id,
                now_utc=ref_utc,
            )
            mutation_results.append(res)
            if res.clarification_prompt:
                clarifications.append(res.clarification_prompt)

        if "manage_open_loops" not in hot_path_tools_called and not _BARE_CONFIRMATION_RE.match(
            raw_user_message
        ):
            for l_item in payload.open_loops:
                if not l_item.is_explicit_user_request:
                    continue
                res = await self._guard.upsert_open_loop(
                    description=l_item.description,
                    loop_type=l_item.loop_type,
                    due_at_utc=l_item.due_at_utc,
                    priority=l_item.priority,
                    source_episode_id=episode_id,
                    now_utc=ref_utc,
                )
                mutation_results.append(res)

        # 4. Emit proactive follow-up into non-blocking queue if meaningful contradiction occurred
        proactive_insight: ProactiveInsight | None = None
        if (
            payload.worth_proactive_followup
            and payload.proactive_question_or_remark
            and payload.proactive_question_or_remark.strip()
        ):
            insight = ProactiveInsight(
                episode_id=episode_id,
                message=payload.proactive_question_or_remark.strip(),
                triggered_by_node_id=contradicted_node_id,
            )
            proactive_insight = insight
            if self._proactive_queue is not None:
                await self._proactive_queue.put(insight)

        return {
            "mutation_results": mutation_results,
            "clarifications": clarifications,
            "proactive_insight": proactive_insight,
        }

    async def process_completed_turn(
        self,
        *,
        raw_user_message: str,
        assistant_response: str,
        hot_path_tools_called: list[str] | None = None,
        now_utc: datetime | None = None,
    ) -> ColdPathTurnReport:
        ref_utc = (now_utc or datetime.now(UTC)).astimezone(UTC)
        final_state: ColdPathGraphState = await self._graph.ainvoke(
            {
                "raw_user_message": raw_user_message,
                "assistant_response": assistant_response,
                "hot_path_tools_called": list(hot_path_tools_called or []),
                "ref_utc": ref_utc,
            }
        )
        payload = final_state["payload"]
        resolved_user = payload.resolved_user_message.strip() or raw_user_message.strip()
        return ColdPathTurnReport(
            episode_id=final_state["episode_id"],
            user_turn_id=final_state["user_turn_id"],
            assistant_turn_id=final_state["asst_turn_id"],
            resolved_user_message=resolved_user,
            mutation_results=final_state.get("mutation_results", []),
            pending_clarifications=final_state.get("clarifications", []),
            proactive_insight=final_state.get("proactive_insight"),
        )

    async def _adjudicate_semantic_loop_duplicate(
        self,
        new_description: str,
        candidates: list[tuple[str, str]],
    ) -> str | None:
        if self._loop_adjudicator is None or not candidates:
            return None
        cand_lines = "\n".join(f"- id={cid}: {desc}" for cid, desc in candidates)
        prompt = (
            f"Candidate Active Tasks:\n{cand_lines}\n\n"
            f"New Task:\n{new_description}\n\n"
            "Return `matching_existing_id` ONLY if the New Task is a paraphrase of the exact same task. "
            "If they differ in target, scope, or action, return null."
        )
        try:
            res = await self._loop_adjudicator.ainvoke(
                [
                    SystemMessage(
                        content="You are a strict task deduplication adjudicator. Never merge distinct tasks."
                    ),
                    HumanMessage(content=prompt),
                ]
            )
            parsed = (
                res
                if isinstance(res, LoopDuplicateAdjudication)
                else LoopDuplicateAdjudication.model_validate(res)
            )
            valid_ids = {cid for cid, _ in candidates}
            if parsed.matching_existing_id in valid_ids:
                return parsed.matching_existing_id
        except Exception as exc:
            logger.debug("Semantic loop duplicate adjudication skipped: %s", exc)
        return None

    async def _patch_prior_unresolved_turn(
        self,
        *,
        episode_id: str,
        current_user_turn_id: int,
        resolved_entity_name: str,
    ) -> None:
        if not resolved_entity_name:
            return
        async with self._vault.read_connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, resolved_content
                FROM conversations
                WHERE episode_id = ? AND role = 'user' AND id < ?
                ORDER BY id DESC
                LIMIT 1;
                """,
                (episode_id, current_user_turn_id),
            )
            prior = await cur.fetchone()

        if prior is None:
            return
        prior_text = str(prior["resolved_content"])
        patched_text = re.sub(
            r"\b(he|she|him|her|they|them)\b",
            resolved_entity_name,
            prior_text,
            count=1,
            flags=re.IGNORECASE,
        )
        if patched_text == prior_text:
            return
        patched_blob = await self._embedder.embed_passage(patched_text)
        await self._vault.patch_conversation_turn_content(
            row_id=int(prior["id"]),
            new_resolved_content=patched_text,
            new_embedding_blob=patched_blob,
        )

    async def _fetch_immediate_turns(self, ref_utc: datetime) -> list[tuple[str, str]]:
        cutoff_utc = to_utc_iso(
            ref_utc - timedelta(minutes=self._cog_cfg.immediate_coref_max_minutes)
        )
        async with self._vault.read_connection() as conn:
            cur = await conn.execute(
                """
                SELECT role, resolved_content
                FROM conversations
                WHERE timestamp_utc >= ?
                ORDER BY id DESC
                LIMIT ?;
                """,
                (cutoff_utc, self._cog_cfg.immediate_coref_window_turns),
            )
            rows = await cur.fetchall()

        ordered = list(reversed(rows))
        return [(str(r["role"]), str(r["resolved_content"])) for r in ordered]

    async def _run_structured_extraction(
        self,
        *,
        raw_user_message: str,
        assistant_response: str,
        immediate_turns: list[tuple[str, str]],
        candidate_nodes: list[CandidateMemoryNode],
        current_local_iso: str,
        current_local_date: str,
    ) -> ColdPathExtractionPayload:
        context_block = (
            "\n".join(f"- {role}: {text}" for role, text in immediate_turns)
            if immediate_turns
            else "(No prior turns in the last few minutes)"
        )
        cand_block = (
            "\n".join(
                f"- node_id={c.node_id} | type={c.node_type} | target_date={c.target_date or 'unspecified'} | statement={c.statement}"
                for c in candidate_nodes
            )
            if candidate_nodes
            else "(No active candidate memory nodes)"
        )
        human_prompt = (
            f"Assistant Name: ONIX\n"
            f"Current Local Time: {current_local_iso} (Today's Date: {current_local_date})\n\n"
            f"Candidate Active Memory Nodes (Check for semantic conflicts/cancellations/completions):\n{cand_block}\n\n"
            f"Immediate Recent Turns (READ-ONLY pronoun context):\n{context_block}\n\n"
            f"Latest User Message (ANALYZE & EXTRACT FROM HERE):\n{raw_user_message}\n\n"
            f"Assistant Reply Given (READ-ONLY context):\n{assistant_response}"
        )
        messages = [
            SystemMessage(content=_EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=human_prompt),
        ]

        for attempt in range(2):
            try:
                result = await self._extractor.ainvoke(messages)
                if isinstance(result, ColdPathExtractionPayload):
                    return result
                return ColdPathExtractionPayload.model_validate(result)
            except Exception as exc:
                logger.warning(
                    "Cold-path structured extraction attempt %d failed: %s",
                    attempt + 1,
                    exc,
                )

        return ColdPathExtractionPayload(resolved_user_message=raw_user_message)