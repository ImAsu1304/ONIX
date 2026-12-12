from __future__ import annotations

import asyncio
import logging
import math
import re
import struct
import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from src.core.config import _DEFAULT_INTENT_ANCHORS
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.core.config import CognitiveConfig, LLMConfig
from src.memory.embedder import OnixEmbedder
from src.memory.tools import OnixMemoryToolkit

logger = logging.getLogger(__name__)

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_-]+)\.output\s*\}\}")


def _unpack_float32_vec(blob: bytes) -> tuple[float, ...]:
    count = len(blob) // 4
    return struct.unpack(f"<{count}f", blob[: count * 4])


def _cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


_INTERROGATIVE_START_RE = re.compile(
    r"^(?:who|what|when|where|why|how|did|do|does|can|could|would|should|is|are|was|were|have|has|had)\b",
    re.IGNORECASE,
)
_REMINDER_ACTION_RE = re.compile(
    r"\b(?:remind(?:er|ers)?|commitment(?:s)?|deadline(?:s)?)\b",
    re.IGNORECASE,
)
_AFFIRMATIVE_REPLY_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|ok|okay|alright|go ahead|do it|set it|please do|confirm)(?:\s+(?:onix|sir))?[\s.!?,]*$",
    re.IGNORECASE,
)
_ASSISTANT_REMINDER_OFFER_RE = re.compile(
    r"\b(?:remind(?:er|ers)?|commitment(?:s)?|deadline(?:s)?)\b.*\?",
    re.IGNORECASE | re.DOTALL,
)


class SemanticIntentGate:
    """3ms CPU semantic router gate using OnixEmbedder (0 VRAM) to bypass pure chit-chat/statements."""

    def __init__(
        self,
        embedder: OnixEmbedder | None,
        *,
        anchors: Sequence[str] | None = None,
        similarity_threshold: float = 0.68,
    ) -> None:
        self._embedder = embedder
        self._anchors: tuple[str, ...] = tuple(
            a.strip()
            for a in (anchors if anchors is not None else _DEFAULT_INTENT_ANCHORS)
            if a.strip()
        )
        self._threshold = similarity_threshold
        self._anchor_vecs: list[tuple[float, ...]] | None = None
        self._init_lock = asyncio.Lock()

    async def _ensure_anchors(self) -> list[tuple[float, ...]]:
        if self._anchor_vecs is not None:
            return self._anchor_vecs
        if self._embedder is None or not self._anchors:
            return []
        async with self._init_lock:
            if self._anchor_vecs is not None:
                return self._anchor_vecs
            vecs: list[tuple[float, ...]] = []
            for anchor in self._anchors:
                blob = await self._embedder.embed_passage(anchor)
                vecs.append(_unpack_float32_vec(blob))
            self._anchor_vecs = vecs
            return vecs

    async def should_bypass_router(
        self,
        user_message: str,
        *,
        history: Sequence[BaseMessage] | None = None,
    ) -> bool:
        cleaned = user_message.strip()
        if not cleaned:
            return True
        if (
            "?" in cleaned
            or _INTERROGATIVE_START_RE.match(cleaned)
            or _REMINDER_ACTION_RE.search(cleaned)
        ):
            return False
        if history and _AFFIRMATIVE_REPLY_RE.match(cleaned):
            last_msg = history[-1]
            if getattr(
                last_msg, "type", ""
            ) == "ai" and _ASSISTANT_REMINDER_OFFER_RE.search(str(last_msg.content)):
                return False
        if self._embedder is None:
            return False

        anchors = await self._ensure_anchors()
        if not anchors:
            return False

        q_blob = await self._embedder.embed_passage(cleaned)
        q_vec = _unpack_float32_vec(q_blob)
        max_sim = max(_cosine_similarity(q_vec, a_vec) for a_vec in anchors)
        return max_sim < self._threshold


class PlannedAgentStep(BaseModel):
    step_id: str = Field(..., description="Unique step identifier e.g. step_1, step_2")
    agent_name: str = Field(
        ...,
        description="Registered independent domain worker name (MemoryRecallAgent or TaskStateAgent)",
    )
    sub_task: str = Field(
        ...,
        description="Self-contained sub-task for this isolated worker. Reference prior wave outputs as {{step_1.output}}.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Empty [] for parallel Wave 1 execution; list prior step_ids for dependent Wave 2+ execution.",
    )


class SituationalExecutionPlan(BaseModel):
    route_mode: Literal["DIRECT_REPLY", "AGENT_WORKFLOW"] = Field(
        ...,
        description=(
            "'AGENT_WORKFLOW' whenever the user asks about OUR/MY past conversations, personal facts/names/preferences, "
            "or setting/listing/completing reminders; 'DIRECT_REPLY' for general science/world knowledge, "
            "declarative statements, cancellations, venting, or chit-chat."
        ),
    )
    steps: list[PlannedAgentStep] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class DomainAgentOutcome:
    step_id: str
    agent_name: str
    wave_index: int
    status: Literal["SUCCESS", "NOT_FOUND", "NEEDS_CLARIFICATION", "ERROR"]
    output: str
    tools_called: list[str] = field(default_factory=list)


class HotPathGraphState(TypedDict, total=False):
    user_message: str
    history: list[BaseMessage]
    system_prompt: str
    time_header: str
    bypass_router: bool
    plan: SituationalExecutionPlan
    outcomes: list[DomainAgentOutcome]
    tools_called: list[str]
    final_reply: str


class DomainWorkerAgent:
    """Isolated domain micro-agent bound strictly to 1-3 role-specific tools."""

    def __init__(
        self,
        *,
        name: str,
        domain_mission: str,
        llm_cfg: LLMConfig,
        tools: list[Any],
    ) -> None:
        self.name = name
        self._domain_mission = domain_mission
        self._tool_map = {t.name: t for t in tools}
        base_llm = ChatOllama(
            base_url=llm_cfg.host,
            model=llm_cfg.model,
            temperature=0.0,
            reasoning=False,
            timeout=llm_cfg.timeout_seconds,
        )
        self._worker_llm = base_llm.bind_tools(tools)

    async def execute(
        self,
        sub_task: str,
        *,
        time_header: str,
        user_message: str = "",
        recent_context: str = "",
    ) -> tuple[str, list[str]]:
        sys_prompt = (
            f"You are {self.name}, an isolated specialist worker inside ONIX.\n"
            f"MISSION: {self._domain_mission}\n"
            "Select and invoke the exact bound tool(s) needed using full details from Original User Message, "
            "Recent Conversation, and Assigned Sub-Task. Never drop specific task names, dates, or time expressions.\n\n"
            f"--- CURRENT TIME ---\n{time_header}"
        )
        human_parts: list[str] = []
        if user_message.strip():
            human_parts.append(f"Original User Message:\n{user_message.strip()}")
        if recent_context.strip():
            human_parts.append(f"Recent Conversation:\n{recent_context.strip()}")
        human_parts.append(f"Assigned Sub-Task:\n{sub_task.strip()}")

        messages: list[BaseMessage] = [
            SystemMessage(content=sys_prompt),
            HumanMessage(content="\n\n".join(human_parts)),
        ]
        tools_called: list[str] = []

        ai_msg: AIMessage = await self._worker_llm.ainvoke(messages)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            return str(ai_msg.content).strip(), tools_called

        tool_outputs: list[str] = []
        for tc in tool_calls:
            t_name = str(tc["name"])
            t_args = dict(tc.get("args") or {})
            tools_called.append(t_name)

            tool_obj = self._tool_map.get(t_name)
            if tool_obj is None:
                tool_outputs.append(
                    f"ERROR: Tool '{t_name}' is not registered on {self.name}."
                )
            else:
                try:
                    raw_res = await tool_obj.ainvoke(t_args)
                    tool_outputs.append(str(raw_res))
                except Exception as exc:
                    tool_outputs.append(f"ERROR: {exc}")

        return "\n".join(tool_outputs), tools_called


_ROUTER_SYSTEM_PROMPT = """You are ONIX's Situational Multi-Agent DAG Router.
Decide whether the user's latest turn requires dispatching isolated domain workers or should be answered directly.

REGISTERED INDEPENDENT WORKERS:
- `MemoryRecallAgent`: Searches past conversation history (`recall_conversations`), retrieves chronological session logs (`check_chronological_window`), and counts exact topic mentions (`count_topic_mentions`).
- `TaskStateAgent`: Creates, lists, completes, or clears/removes scheduled reminders and commitments (`manage_open_loops`).

STRICT BOUNDARY RULES:
1. Choose `AGENT_WORKFLOW` with `MemoryRecallAgent` ONLY when the query asks about OUR/MY/YOUR past conversations, personal facts, people, projects, or exact mention counts.
2. Choose `AGENT_WORKFLOW` with `TaskStateAgent` ONLY when the user asks to set, schedule, list, complete, or clear/remove reminders or commitments—or replies affirmatively after the assistant offered to set or clear a reminder in `Recent Conversation`.
3. Choose `DIRECT_REPLY` (`steps = []`) for ALL general world/science/history knowledge questions, follow-up explanations, declarative statements, cancellations, venting, or chit-chat.
4. Extract `sub_task` strictly from `Latest User Message` (or the confirmed reminder offer in `Recent Conversation` on an affirmative reply)—never copy nouns from the abstract patterns below.

<routing_examples_only>
- "When did [event or phenomenon X] come into existence?" -> `DIRECT_REPLY` (general world/science fact)
- "Can [concept X] do [behavior Y]?" -> `DIRECT_REPLY` (general knowledge question)
- "When did we speak about [topic X]?" -> `AGENT_WORKFLOW` (`MemoryRecallAgent`: recall_conversations)
- "Last week did we speak about [topic X]?" -> `AGENT_WORKFLOW` (`MemoryRecallAgent`: recall_conversations)
- "What is my [personal relation or attribute X]?" -> `AGENT_WORKFLOW` (`MemoryRecallAgent`: recall_conversations)
- "What did we discuss [time window X]?" -> `AGENT_WORKFLOW` (`MemoryRecallAgent`: check_chronological_window)
- "How many times did I mention [term X]?" -> `AGENT_WORKFLOW` (`MemoryRecallAgent`: count_topic_mentions)
- "Remind me [time X] to [task Y]." -> `AGENT_WORKFLOW` (`TaskStateAgent`: manage_open_loops)
- Assistant: "Would you like me to set a reminder for [task X] at [time Y]?" + User: "Yes." -> `AGENT_WORKFLOW` (`TaskStateAgent`: manage_open_loops for [task X] at [time Y])
- "The [plan X] is cancelled." -> `DIRECT_REPLY` (declarative update; background Cold Path handles state transition)
</routing_examples_only>"""


class MultiAgentOrchestrator:
    """Compiled LangGraph Hot Path: semantic_gate -> router -> tool_executor -> synthesizer."""

    def __init__(
        self,
        *,
        llm_cfg: LLMConfig,
        cognitive_cfg: CognitiveConfig,
        toolkit: OnixMemoryToolkit,
        embedder: OnixEmbedder | None = None,
        causal_barrier: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._cog_cfg = cognitive_cfg
        self._causal_barrier = causal_barrier
        self._semantic_gate = SemanticIntentGate(
            embedder,
            anchors=cognitive_cfg.intent_anchors,
            similarity_threshold=cognitive_cfg.intent_similarity_threshold,
        )

        router_base = ChatOllama(
            base_url=llm_cfg.host,
            model=llm_cfg.model,
            temperature=0.0,
            reasoning=False,
            timeout=llm_cfg.timeout_seconds,
        )
        self._router = router_base.with_structured_output(SituationalExecutionPlan)

        self._synthesizer = ChatOllama(
            base_url=llm_cfg.host,
            model=llm_cfg.model,
            temperature=llm_cfg.temperature,
            reasoning=llm_cfg.default_think,
            timeout=llm_cfg.timeout_seconds,
        )

        self._workers: dict[str, DomainWorkerAgent] = {
            "MemoryRecallAgent": DomainWorkerAgent(
                name="MemoryRecallAgent",
                domain_mission=(
                    "Retrieve historical conversation episodes, chronological session logs, and exact mention counts. "
                    "Use `recall_conversations` for topic or fact lookups, `check_chronological_window` for time-slice queries, "
                    "and `count_topic_mentions` for exact counts."
                ),
                llm_cfg=llm_cfg,
                tools=toolkit.as_recall_tools(),
            ),
            "TaskStateAgent": DomainWorkerAgent(
                name="TaskStateAgent",
                domain_mission=(
                    "Schedule, list, complete, or clear persistent real-world reminders and commitments via `manage_open_loops`. "
                    "Use `action='COMPLETE'` to clear/remove/complete a single named reminder, and `action='CLEAR_ALL'` when asked to clear/remove all reminders. "
                    "Copy the user's exact time words (e.g. '7:14 PM', 'tomorrow at 9 AM') into `time_expression` without doing "
                    "any timezone or ISO math. If the user corrects a time mid-sentence (e.g. '7 o clock 9 pm'), extract only the final corrected time."
                ),
                llm_cfg=llm_cfg,
                tools=toolkit.as_task_tools(),
            ),
        }

        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder = StateGraph(HotPathGraphState)
        builder.add_node("semantic_gate", self._node_semantic_gate)
        builder.add_node("router", self._node_router)
        builder.add_node("tool_executor", self._node_tool_executor)
        builder.add_node("synthesizer", self._node_synthesizer)

        builder.add_edge(START, "semantic_gate")
        builder.add_conditional_edges(
            "semantic_gate",
            self._route_after_gate,
            {
                "bypass": "synthesizer",
                "classify": "router",
            },
        )
        builder.add_conditional_edges(
            "router",
            self._route_after_router,
            {
                "execute": "tool_executor",
                "direct": "synthesizer",
            },
        )
        builder.add_edge("tool_executor", "synthesizer")
        builder.add_edge("synthesizer", END)
        return builder.compile()

    @staticmethod
    def _route_after_gate(
        state: HotPathGraphState,
    ) -> Literal["bypass", "classify"]:
        return "bypass" if state.get("bypass_router", False) else "classify"

    @staticmethod
    def _route_after_router(
        state: HotPathGraphState,
    ) -> Literal["execute", "direct"]:
        plan = state.get("plan")
        if plan is not None and plan.route_mode == "AGENT_WORKFLOW" and plan.steps:
            return "execute"
        return "direct"

    async def _node_semantic_gate(self, state: HotPathGraphState) -> dict[str, Any]:
        bypass = await self._semantic_gate.should_bypass_router(
            state["user_message"],
            history=state.get("history"),
        )
        if bypass:
            return {
                "bypass_router": True,
                "plan": SituationalExecutionPlan(route_mode="DIRECT_REPLY", steps=[]),
                "outcomes": [],
                "tools_called": [],
            }
        return {"bypass_router": False}

    async def _node_router(self, state: HotPathGraphState) -> dict[str, Any]:
        history = state.get("history", [])
        recent_snippet = (
            "\n".join(f"- {m.type}: {str(m.content)}" for m in history[-4:]) or "(none)"
        )
        human_prompt = (
            f"Current Time:\n{state['time_header']}\n\n"
            f"Recent Conversation:\n{recent_snippet}\n\n"
            f"Latest User Message:\n{state['user_message']}"
        )
        try:
            res = await self._router.ainvoke(
                [
                    SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
                    HumanMessage(content=human_prompt),
                ]
            )
            plan = (
                res
                if isinstance(res, SituationalExecutionPlan)
                else SituationalExecutionPlan.model_validate(res)
            )
        except Exception as exc:
            logger.warning("Situational router fallback to DIRECT_REPLY: %s", exc)
            plan = SituationalExecutionPlan(route_mode="DIRECT_REPLY", steps=[])
        return {"plan": plan}

    async def _node_tool_executor(self, state: HotPathGraphState) -> dict[str, Any]:
        if self._causal_barrier is not None:
            await self._causal_barrier()

        plan = state["plan"]
        history = state.get("history", [])
        recent_snippet = (
            "\n".join(f"- {m.type}: {str(m.content)}" for m in history[-4:]) or ""
        )
        outcomes = await self._execute_dag_waves(
            plan.steps,
            time_header=state["time_header"],
            user_message=state["user_message"],
            recent_context=recent_snippet,
        )
        tools_called: list[str] = []
        for out in outcomes:
            tools_called.extend(out.tools_called)
        return {"outcomes": outcomes, "tools_called": tools_called}

    @staticmethod
    def _extract_chunk_text(chunk: Any) -> str:
        content = getattr(chunk, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "".join(parts)
        return str(content) if content else ""

    @staticmethod
    def _build_synthesizer_messages(state: HotPathGraphState) -> list[BaseMessage]:
        synth_messages: list[BaseMessage] = [
            SystemMessage(content=state["system_prompt"]),
            *state.get("history", []),
            HumanMessage(content=state["user_message"]),
        ]

        outcomes = state.get("outcomes", [])
        if outcomes:
            report_lines = [
                f"Findings from {o.agent_name}:\n{o.output}" for o in outcomes
            ]
            synth_messages.append(
                SystemMessage(
                    content=(
                        "--- RETRIEVED TOOL FINDINGS ---\n"
                        + "\n\n".join(report_lines)
                        + "\nAnswer naturally and directly using only these verified findings without database jargon."
                    )
                )
            )
        return synth_messages

    async def _node_synthesizer(self, state: HotPathGraphState) -> dict[str, Any]:
        synth_messages = self._build_synthesizer_messages(state)
        final_ai: AIMessage = await self._synthesizer.ainvoke(synth_messages)
        return {"final_reply": str(final_ai.content).strip()}

    def register_worker(self, worker: DomainWorkerAgent) -> None:
        self._workers[worker.name] = worker

    async def run_turn(
        self,
        *,
        user_message: str,
        history: list[BaseMessage],
        system_prompt: str,
        time_header: str,
    ) -> tuple[str, list[str]]:
        final_state: HotPathGraphState = await self._graph.ainvoke(
            {
                "user_message": user_message,
                "history": history,
                "system_prompt": system_prompt,
                "time_header": time_header,
            }
        )
        return final_state["final_reply"], final_state.get("tools_called", [])

    async def stream_turn(
        self,
        *,
        user_message: str,
        history: list[BaseMessage],
        system_prompt: str,
        time_header: str,
        on_token: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> tuple[str, list[str]]:
        """Executes gate/router/tools and streams synthesizer tokens incrementally."""
        state: HotPathGraphState = {
            "user_message": user_message,
            "history": history,
            "system_prompt": system_prompt,
            "time_header": time_header,
        }
        state.update(await self._node_semantic_gate(state))

        if self._route_after_gate(state) == "classify":
            state.update(await self._node_router(state))
            if self._route_after_router(state) == "execute":
                state.update(await self._node_tool_executor(state))

        synth_messages = self._build_synthesizer_messages(state)
        chunks: list[str] = []

        async for chunk in self._synthesizer.astream(synth_messages):
            delta = self._extract_chunk_text(chunk)
            if not delta:
                continue
            chunks.append(delta)
            if on_token is not None:
                res = on_token(delta)
                if inspect.isawaitable(res):
                    await res

        full_reply = "".join(chunks).strip()
        return full_reply, state.get("tools_called", [])

    async def _execute_dag_waves(
        self,
        steps: list[PlannedAgentStep],
        *,
        time_header: str,
        user_message: str,
        recent_context: str,
    ) -> list[DomainAgentOutcome]:
        remaining = {s.step_id: s for s in steps}
        completed: dict[str, DomainAgentOutcome] = {}
        ordered_results: list[DomainAgentOutcome] = []

        for wave_idx in range(1, self._cog_cfg.max_dag_waves + 1):
            if not remaining:
                break
            ready = [
                s
                for s in remaining.values()
                if all(dep in completed for dep in s.depends_on)
            ]
            if not ready:
                break

            batch = ready[: self._cog_cfg.max_parallel_batch_size]
            coros = [
                self._run_single_worker_step(
                    step=step,
                    wave_index=wave_idx,
                    completed=completed,
                    time_header=time_header,
                    user_message=user_message,
                    recent_context=recent_context,
                )
                for step in batch
            ]
            wave_outcomes = await asyncio.gather(*coros)
            for outcome in wave_outcomes:
                completed[outcome.step_id] = outcome
                ordered_results.append(outcome)
                remaining.pop(outcome.step_id, None)

        return ordered_results

    async def _run_single_worker_step(
        self,
        *,
        step: PlannedAgentStep,
        wave_index: int,
        completed: dict[str, DomainAgentOutcome],
        time_header: str,
        user_message: str,
        recent_context: str,
    ) -> DomainAgentOutcome:
        worker = self._workers.get(step.agent_name)
        if worker is None:
            return DomainAgentOutcome(
                step_id=step.step_id,
                agent_name=step.agent_name,
                wave_index=wave_index,
                status="ERROR",
                output=f"Unknown domain worker '{step.agent_name}'.",
            )

        resolved_task = _PLACEHOLDER_RE.sub(
            lambda m: (
                completed[m.group(1)].output if m.group(1) in completed else m.group(0)
            ),
            step.sub_task,
        )
        output, tools_called = await worker.execute(
            resolved_task,
            time_header=time_header,
            user_message=user_message,
            recent_context=recent_context,
        )
        status: Literal["SUCCESS", "NOT_FOUND", "NEEDS_CLARIFICATION", "ERROR"] = (
            "SUCCESS"
        )
        if output.startswith("ERROR:"):
            status = "ERROR"
        elif "NOT_FOUND" in output or "NEVER_DISCUSSED" in output:
            status = "NOT_FOUND"

        return DomainAgentOutcome(
            step_id=step.step_id,
            agent_name=step.agent_name,
            wave_index=wave_index,
            status=status,
            output=output,
            tools_called=tools_called,
        )
