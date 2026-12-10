from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from src.core.config import CognitiveConfig, LLMConfig, MemoryConfig, RetrievalConfig
from src.memory.cold_path import (
    CognitiveColdPath,
    ColdPathExtractionPayload,
    ExtractedEntityItem,
    ExtractedOpenLoopItem,
    ExtractedProfileItem,
    NewMemoryNodeProposal,
    NodeTransitionDecision,
    ProactiveInsight,
)
from src.memory.embedder import OnixEmbedder
from src.memory.executor import DagBatchToolExecutor, ToolInvocationSpec
from src.memory.guard import MemoryGuardEngine, classify_loop_pair
from src.memory.retrieval import OnixRetriever
from src.memory.temporal import TemporalResolver
from src.memory.tools import OnixMemoryToolkit
from src.memory.vault import OnixVault


class ScriptedColdExtractor:
    def __init__(self, steps: list[Any]) -> None:
        self._steps = list(steps)
        self.call_count = 0

    async def ainvoke(self, messages: Any) -> ColdPathExtractionPayload:
        self.call_count += 1
        step = self._steps.pop(0)
        if callable(step):
            return step(messages)
        return step


@pytest.mark.asyncio
async def test_guard_two_stage_dedup_clarifications_and_toolkit_safety(
    tmp_path: Path,
    shared_emb_cache_dir: Path,
    shared_embedder: OnixEmbedder,
) -> None:
    mem_cfg = MemoryConfig(
        db_path=tmp_path / "guard_vault.db",
        embedding_cache_dir=shared_emb_cache_dir,
    )
    cog_cfg = CognitiveConfig()
    ret_cfg = RetrievalConfig()

    vault = OnixVault(mem_cfg)
    await vault.open()
    temporal = TemporalResolver(mem_cfg, ret_cfg)
    retriever = OnixRetriever(vault, shared_embedder, ret_cfg, mem_cfg)

    adjudicator_calls: list[str] = []

    async def fake_semantic_adjudicator(
        new_desc: str, candidates: list[tuple[str, str]]
    ) -> str | None:
        adjudicator_calls.append(new_desc)
        for cid, desc in candidates:
            if "milk" in desc.lower() and "milk" in new_desc.lower():
                return cid
        return None

    guard = MemoryGuardEngine(
        vault, cog_cfg, semantic_duplicate_checker=fake_semantic_adjudicator
    )
    toolkit = OnixMemoryToolkit(
        vault=vault,
        retriever=retriever,
        temporal=temporal,
        guard=guard,
        cognitive_cfg=cog_cfg,
    )

    try:
        # 1. Stage-1 deterministic loop pair boundaries
        assert (
            classify_loop_pair("Finish Phase 3 report", "Finish Phase 4 report")
            == "DISTINCT"
        )
        assert classify_loop_pair("Call Raj tonight", "Call Ram tonight") == "DISTINCT"
        assert (
            classify_loop_pair(
                "Remind me tonight to push code",
                "Please remind me to push code tomorrow",
            )
            == "EXACT_DUP"
        )
        assert (
            classify_loop_pair(
                "Buy fresh milk and brown bread",
                "Pick up milk and bread from store",
            )
            == "AMBIGUOUS_CANDIDATE"
        )

        # 2. Noise rejection & two-stage open-loop dedup
        noise = await guard.upsert_open_loop(description="Tell me a short story")
        assert noise.outcome == "SKIPPED_NON_FACTUAL"

        r_milk_1 = await guard.upsert_open_loop(
            description="Buy fresh milk and brown bread",
            due_at_utc="2026-12-08T14:00:00Z",
        )
        assert r_milk_1.outcome == "APPLIED"

        # Paraphrase hits AMBIGUOUS_CANDIDATE -> triggers Stage-2 adjudicator -> deduplicated
        r_milk_2 = await guard.upsert_open_loop(
            description="Pick up milk and bread from store",
            due_at_utc="2026-12-08T14:00:00Z",
        )
        assert r_milk_2.outcome == "NOOP_ALREADY_KNOWN"
        assert len(adjudicator_calls) == 1

        # Distinct numeric phases stay separate AND trigger ambiguous-match guard on partial COMPLETE
        await guard.upsert_open_loop(description="Submit Phase 3 report")
        await guard.upsert_open_loop(description="Submit Phase 4 report")

        ambig_complete = await toolkit.manage_open_loops(
            action="COMPLETE", description="Submit Phase report"
        )
        assert "Multiple active reminders match" in ambig_complete

        exact_complete = await toolkit.manage_open_loops(
            action="COMPLETE", description="Submit Phase 3 report"
        )
        assert "Completed reminder: 'Submit Phase 3 report'" in exact_complete

        # 3. Profile venting quarantine & silent contradiction clarification
        vent = await guard.upsert_profile_fact(
            category="PREFERENCE",
            fact_key="coding_stance",
            fact_value="I hate coding and want to quit coding right now",
        )
        assert vent.outcome == "PENDING_GUARD"

        loc1 = await guard.upsert_profile_fact(
            category="IDENTITY", fact_key="location", fact_value="Hyderabad"
        )
        assert loc1.outcome == "APPLIED"

        loc2 = await guard.upsert_profile_fact(
            category="IDENTITY", fact_key="location", fact_value="Bengaluru"
        )
        assert loc2.outcome == "PENDING_GUARD"
        assert loc2.clarification_prompt is not None
        assert "Hyderabad" in loc2.clarification_prompt

        # 4. Entity domain collision (friend vs cricketer) & sentiment flip guard
        await guard.upsert_entity_and_attribute(
            canonical_name="Rohit",
            entity_type="PERSON",
            attribute_key="relation",
            attribute_value="friend",
        )
        collision = await guard.upsert_entity_and_attribute(
            canonical_name="Rohit",
            entity_type="PERSON",
            attribute_key="domain",
            attribute_value="cricketer",
        )
        assert collision.outcome == "CLARIFICATION_NEEDED"
    finally:
        await vault.close()


@pytest.mark.asyncio
async def test_cold_path_bitemporal_lifecycle_pronoun_patch_and_query_skip(
    tmp_path: Path,
    shared_emb_cache_dir: Path,
    shared_embedder: OnixEmbedder,
) -> None:
    mem_cfg = MemoryConfig(
        db_path=tmp_path / "cold_path_vault.db",
        embedding_cache_dir=shared_emb_cache_dir,
        timezone="Asia/Kolkata",
    )
    cog_cfg = CognitiveConfig()
    ret_cfg = RetrievalConfig()
    llm_cfg = LLMConfig(host="http://127.0.0.1:11434", model="onix")

    vault = OnixVault(mem_cfg)
    await vault.open()
    temporal = TemporalResolver(mem_cfg, ret_cfg)
    guard = MemoryGuardEngine(vault, cog_cfg)
    proactive_q: asyncio.Queue[ProactiveInsight] = asyncio.Queue()

    def _cancel_park_plan(messages: Any) -> ColdPathExtractionPayload:
        prompt_text = str(messages[-1].content)
        node_id = prompt_text.split("node_id=")[1].split(" ")[0]
        return ColdPathExtractionPayload(
            resolved_user_message="I am staying home all day today.",
            new_memory_nodes=[
                NewMemoryNodeProposal(
                    statement="User is staying home all day.",
                    node_type="EXCLUSIVE_STANCE",
                    target_date_expression="today",
                )
            ],
            node_transitions=[
                NodeTransitionDecision(
                    target_node_id=node_id,
                    relation="CONTRADICTS",
                    new_status="CANCELLED",
                    reason="Staying home all day contradicts going to the park today.",
                )
            ],
            worth_proactive_followup=True,
            proactive_question_or_remark="Noted, Sir—did the park plan get postponed?",
        )

    extractor = ScriptedColdExtractor(
        [
            # Turn 1: Create park plan for today + duplicate proposal that must be suppressed
            ColdPathExtractionPayload(
                resolved_user_message="I am going to the park with friends today.",
                new_memory_nodes=[
                    NewMemoryNodeProposal(
                        statement="User plans to go to the park with friends.",
                        node_type="PLAN",
                        target_date_expression="today",
                    ),
                ],
                # Hallucinated entity not in turn & vocative ONIX must be ignored
                entities=[
                    ExtractedEntityItem(
                        canonical_name="ONIX",
                        entity_type="SYSTEM",
                    ),
                    ExtractedEntityItem(
                        canonical_name="GhostPerson",
                        entity_type="PERSON",
                        attribute_key="role",
                        attribute_value="hallucinated",
                    ),
                ],
            ),
            # Turn 2: Mutually exclusive stance cancels Turn 1 plan + emits proactive insight
            _cancel_park_plan,
            # Turn 3: Unanchored pronoun -> records clarification
            ColdPathExtractionPayload(
                resolved_user_message="He fixed the production bug.",
                has_unresolved_ambiguous_pronoun=True,
                ambiguous_pronoun_token="he",
            ),
            # Turn 4: Identifies referent -> resolves clarification & patches Turn 3 in vault!
            ColdPathExtractionPayload(
                resolved_user_message="I meant Aman fixed it.",
                resolved_prior_clarification=True,
                entities=[
                    ExtractedEntityItem(
                        canonical_name="Aman",
                        entity_type="PERSON",
                        attribute_key="contribution",
                        attribute_value="fixed the production bug",
                    )
                ],
            ),
        ]
    )

    cold_path = CognitiveColdPath(
        vault=vault,
        embedder=shared_embedder,
        temporal=temporal,
        guard=guard,
        llm_cfg=llm_cfg,
        memory_cfg=mem_cfg,
        cognitive_cfg=cog_cfg,
        structured_extractor=extractor,
        proactive_queue=proactive_q,
    )

    try:
        t0 = datetime(2026, 12, 8, 4, 0, 0, tzinfo=UTC)  # 09:30 IST

        # Pure question fast-skips LLM judge completely (call_count stays 0)
        q_rep = await cold_path.process_completed_turn(
            raw_user_message="When did we speak about black holes?",
            assistant_response="We haven't discussed black holes yet, Sir.",
            now_utc=t0,
        )
        assert extractor.call_count == 0
        assert q_rep.proactive_insight is None

        # Turn 1: Create park plan
        rep1 = await cold_path.process_completed_turn(
            raw_user_message="ONIX, I am going to the park with friends today.",
            assistant_response="Enjoy the fresh air, Sir.",
            now_utc=t0,
        )
        assert extractor.call_count == 1
        assert rep1.proactive_insight is None

        # Turn 2: Mutual exclusion cancels park plan & enqueues proactive insight
        rep2 = await cold_path.process_completed_turn(
            raw_user_message="Actually I am staying home all day today.",
            assistant_response="Understood, Sir.",
            now_utc=datetime(2026, 12, 8, 5, 0, 0, tzinfo=UTC),
        )
        assert rep2.proactive_insight is not None
        assert not proactive_q.empty()
        queued = await proactive_q.get()
        assert "park plan" in queued.message

        async with vault.read_connection() as rconn:
            cur = await rconn.execute(
                "SELECT statement, status, updated_at_utc FROM memory_nodes ORDER BY created_at_utc ASC;"
            )
            nodes = await cur.fetchall()
            assert len(nodes) == 2
            assert nodes[0]["status"] == "CANCELLED"
            assert nodes[1]["status"] == "ACTIVE"

            # Verify ONIX & GhostPerson were never stored
            ent_cur = await rconn.execute("SELECT canonical_name FROM entities;")
            assert await ent_cur.fetchall() == []

        # Turn 3 & Turn 4: Unanchored pronoun -> retroactive turn patching
        rep3 = await cold_path.process_completed_turn(
            raw_user_message="He fixed the production bug.",
            assistant_response="Who are you referring to, Sir?",
            now_utc=datetime(2026, 12, 8, 6, 0, 0, tzinfo=UTC),
        )
        assert len(rep3.pending_clarifications) == 1

        await cold_path.process_completed_turn(
            raw_user_message="I meant Aman fixed it.",
            assistant_response="Got it, Sir.",
            now_utc=datetime(2026, 12, 8, 6, 1, 0, tzinfo=UTC),
        )

        async with vault.read_connection() as rconn:
            turn_cur = await rconn.execute(
                "SELECT resolved_content FROM conversations WHERE id = ?;",
                (rep3.user_turn_id,),
            )
            patched_row = await turn_cur.fetchone()
            assert patched_row["resolved_content"] == "Aman fixed the production bug."
    finally:
        await vault.close()


@pytest.mark.asyncio
async def test_dag_batch4_parallel_and_dependent_tool_execution() -> None:
    cog_cfg = CognitiveConfig(max_parallel_batch_size=4)

    async def echo_tool(val: str) -> str:
        return f"res:{val}"

    executor = DagBatchToolExecutor(registry={"echo": echo_tool}, config=cog_cfg)

    specs = [
        ToolInvocationSpec(step_id=f"s{i}", tool_name="echo", args={"val": str(i)})
        for i in range(1, 13)
    ]
    specs.append(
        ToolInvocationSpec(
            step_id="s13_dependent",
            tool_name="echo",
            args={"val": "{{s12.output}}+chained"},
            depends_on=["s12"],
        )
    )

    outcomes = await executor.execute_plan(specs)
    assert len(outcomes) == 13
    assert [o for o in outcomes if o.wave_index == 2][0].output == "res:res:12+chained"