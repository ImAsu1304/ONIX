from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from src.core.agents import (
    DomainWorkerAgent,
    MultiAgentOrchestrator,
    PlannedAgentStep,
    SemanticIntentGate,
    SituationalExecutionPlan,
)
from src.core.config import (
    CognitiveConfig,
    LLMConfig,
    MemoryConfig,
    OnixSettings,
    RetrievalConfig,
    VoiceConfig,
)
from src.core.engine import OnixConversationEngine
from src.memory.cold_path import (
    ColdPathExtractionPayload,
    NewMemoryNodeProposal,
    NodeTransitionDecision,
)
from src.memory.embedder import OnixEmbedder
from src.memory.guard import MemoryGuardEngine
from src.memory.retrieval import OnixRetriever
from src.memory.temporal import TemporalResolver
from src.memory.tools import OnixMemoryToolkit
from src.memory.vault import OnixVault


@pytest.mark.asyncio
async def test_semantic_intent_gate_cpu_routing_boundaries(
    shared_embedder: OnixEmbedder,
) -> None:
    gate = SemanticIntentGate(shared_embedder)

    # Pure declarative statements & venting -> bypassed (0 router LLM calls)
    assert await gate.should_bypass_router("The movie plan is cancelled.") is True
    assert (
        await gate.should_bypass_router(
            "I am planning to watch Doomsday movie with my friends."
        )
        is True
    )
    assert (
        await gate.should_bypass_router("I am really tired after today's lab session.")
        is True
    )

    # Paraphrased memory/reminder intents WITHOUT '?' -> NOT bypassed (sent to Router)
    assert (
        await gate.should_bypass_router("Recall what we talked about earlier.") is False
    )
    assert (
        await gate.should_bypass_router("You never gave me that Docker command.")
        is False
    )
    assert (
        await gate.should_bypass_router("Remind me tomorrow at 9 AM to push the code.")
        is False
    )

    # Interrogatives ('?') -> NOT bypassed so Router distinguishes general vs personal
    assert (
        await gate.should_bypass_router("When did black holes come into existence?")
        is False
    )
    assert (
        await gate.should_bypass_router("When did we speak about black holes?") is False
    )

    custom_gate = SemanticIntentGate(
        shared_embedder,
        anchors=["Activate stealth protocol"],
        similarity_threshold=0.68,
    )

    assert await custom_gate.should_bypass_router("Activate stealth protocol") is False


@pytest.mark.asyncio
async def test_multi_agent_orchestrator_contrastive_routing_and_wave_placeholders(
    tmp_path: Path,
    shared_emb_cache_dir: Path,
    shared_embedder: OnixEmbedder,
) -> None:
    mem_cfg = MemoryConfig(
        db_path=tmp_path / "orch_vault.db",
        embedding_cache_dir=shared_emb_cache_dir,
    )
    cog_cfg = CognitiveConfig()
    ret_cfg = RetrievalConfig()
    llm_cfg = LLMConfig(host="http://127.0.0.1:11434", model="onix")

    vault = OnixVault(mem_cfg)
    await vault.open()
    temporal = TemporalResolver(mem_cfg, ret_cfg)
    guard = MemoryGuardEngine(vault, cog_cfg)
    retriever = OnixRetriever(vault, shared_embedder, ret_cfg, mem_cfg)
    toolkit = OnixMemoryToolkit(
        vault=vault,
        retriever=retriever,
        temporal=temporal,
        guard=guard,
        cognitive_cfg=cog_cfg,
    )

    orchestrator = MultiAgentOrchestrator(
        llm_cfg=llm_cfg,
        cognitive_cfg=cog_cfg,
        toolkit=toolkit,
        embedder=shared_embedder,
    )

    class FakeRouter:
        async def ainvoke(
            self, messages: list[BaseMessage]
        ) -> SituationalExecutionPlan:
            text = str(messages[-1].content)
            if "When did black holes come into existence?" in text:
                return SituationalExecutionPlan(route_mode="DIRECT_REPLY", steps=[])
            if "When did we speak about black holes?" in text:
                return SituationalExecutionPlan(
                    route_mode="AGENT_WORKFLOW",
                    steps=[
                        PlannedAgentStep(
                            step_id="step_1",
                            agent_name="MemoryRecallAgent",
                            sub_task="Search past discussions about black holes.",
                        )
                    ],
                )
            return SituationalExecutionPlan(
                route_mode="AGENT_WORKFLOW",
                steps=[
                    PlannedAgentStep(
                        step_id="step_1",
                        agent_name="Wave1Worker",
                        sub_task="Fetch base code",
                    ),
                    PlannedAgentStep(
                        step_id="step_2",
                        agent_name="Wave2Worker",
                        sub_task="Wrap {{step_1.output}}",
                        depends_on=["step_1"],
                    ),
                ],
            )

    class FakeRecallWorker:
        name = "MemoryRecallAgent"

        async def execute(self, sub_task: str, **_kwargs: Any) -> tuple[str, list[str]]:
            res = await toolkit.recall_conversations(query="black holes")
            return res, ["recall_conversations"]

    class EchoWaveWorker:
        def __init__(self, name: str) -> None:
            self.name = name

        async def execute(self, sub_task: str, **_kwargs: Any) -> tuple[str, list[str]]:
            return f"{self.name}({sub_task})", ["echo_tool"]

    class FakeSynthesizer:
        async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
            joined = "\n".join(str(m.content) for m in messages)
            if "NEVER_DISCUSSED" in joined:
                return AIMessage(content="We have not discussed black holes yet, Sir.")
            if "Wave2Worker(" in joined:
                return AIMessage(
                    content=joined.split("Findings from Wave2Worker:\n")[
                        1
                    ].splitlines()[0]
                )
            return AIMessage(
                content="Black holes formed shortly after the first massive stars collapsed, Sir."
            )

    orchestrator._router = FakeRouter()
    orchestrator._workers["MemoryRecallAgent"] = FakeRecallWorker()  # type: ignore[assignment]
    orchestrator.register_worker(EchoWaveWorker("Wave1Worker"))  # type: ignore[arg-type]
    orchestrator.register_worker(EchoWaveWorker("Wave2Worker"))  # type: ignore[arg-type]
    orchestrator._synthesizer = FakeSynthesizer()

    try:
        # 1. General science fact -> DIRECT_REPLY (0 tools called)
        r_general, t_general = await orchestrator.run_turn(
            user_message="When did black holes come into existence?",
            history=[],
            system_prompt="You are ONIX.",
            time_header="2026-12-08 21:00 IST",
        )
        assert t_general == []
        assert "first massive stars" in r_general

        # 2. Personal conversation history -> MemoryRecallAgent -> NEVER_DISCUSSED handled cleanly
        r_personal, t_personal = await orchestrator.run_turn(
            user_message="When did we speak about black holes?",
            history=[],
            system_prompt="You are ONIX.",
            time_header="2026-12-08 21:00 IST",
        )
        assert t_personal == ["recall_conversations"]
        assert r_personal == "We have not discussed black holes yet, Sir."

        # 3. Multi-wave DAG placeholder resolution ({{step_1.output}})
        r_wave, t_wave = await orchestrator.run_turn(
            user_message="Run chained workflow?",
            history=[],
            system_prompt="You are ONIX.",
            time_header="2026-12-08 21:00 IST",
        )
        assert t_wave == ["echo_tool", "echo_tool"]
        assert r_wave == "Wave2Worker(Wrap Wave1Worker(Fetch base code))"
    finally:
        await vault.close()


@pytest.mark.asyncio
async def test_end_to_end_path_b_fifo_cold_queue_and_proactive_contradiction(
    tmp_path: Path,
    shared_emb_cache_dir: Path,
) -> None:
    settings = OnixSettings(
        llm=LLMConfig(host="http://127.0.0.1:11434", model="onix"),
        voice=VoiceConfig(enabled=False, model_path=tmp_path / "unused.onnx"),
        memory=MemoryConfig(
            db_path=tmp_path / "e2e_path_b.db",
            embedding_cache_dir=shared_emb_cache_dir,
        ),
        retrieval=RetrievalConfig(),
        cognitive=CognitiveConfig(),
    )

    class FakeHotChatModel:
        def __init__(self) -> None:
            self.seen_system_prompts: list[str] = []
            self._turn = 0

        async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
            sys_msg = next(m for m in messages if isinstance(m, SystemMessage))
            self.seen_system_prompts.append(str(sys_msg.content))

            if any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="You told me your father's name is Rajesh, Sir."
                )

            self._turn += 1
            if self._turn == 1:
                return AIMessage(content="Got it, Sir.")
            if self._turn == 2:
                return AIMessage(content="Sounds like a fun movie night, Sir.")
            if self._turn == 3:
                return AIMessage(content="Understood, Sir.")

            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_father",
                        "name": "recall_conversations",
                        "args": {"query": "father's name"},
                    }
                ],
            )

    class FakeColdExtractor:
        def __init__(self) -> None:
            self._step = 0

        async def ainvoke(self, messages: Any) -> ColdPathExtractionPayload:
            self._step += 1
            if self._step == 1:
                await asyncio.sleep(
                    0.05
                )  # Verify FIFO ordering holds even if Turn 1 is slower
                return ColdPathExtractionPayload(
                    resolved_user_message="My father's name is Rajesh.",
                    new_memory_nodes=[
                        NewMemoryNodeProposal(
                            statement="User's father's name is Rajesh.",
                            node_type="FACT",
                        )
                    ],
                )
            if self._step == 2:
                return ColdPathExtractionPayload(
                    resolved_user_message="I am planning to watch Doomsday movie with friends.",
                    new_memory_nodes=[
                        NewMemoryNodeProposal(
                            statement="User plans to watch Doomsday movie with friends.",
                            node_type="PLAN",
                        )
                    ],
                )
            prompt_text = str(messages[-1].content)
            node_id = prompt_text.split("node_id=")[1].split(" ")[0]
            return ColdPathExtractionPayload(
                resolved_user_message="The movie plan is cancelled.",
                node_transitions=[
                    NodeTransitionDecision(
                        target_node_id=node_id,
                        relation="CONTRADICTS",
                        new_status="CANCELLED",
                        reason="User cancelled the active movie plan.",
                    )
                ],
                worth_proactive_followup=True,
                proactive_question_or_remark="Sorry to hear that, Sir—did something come up?",
            )

    fake_hot = FakeHotChatModel()
    fake_cold = FakeColdExtractor()
    engine = OnixConversationEngine(
        settings,
        hot_llm=fake_hot,
        structured_extractor=fake_cold,
    )
    await engine.start()

    try:
        # Enqueue Turn 1, Turn 2, Turn 3 asynchronously (non-inline) to verify FIFO cold-queue ordering
        await engine.handle_user_turn(
            "My father's name is Rajesh.",
            run_cold_path_inline=False,
            now_utc=datetime(2026, 12, 8, 8, 0, 0, tzinfo=UTC),
        )
        await engine.handle_user_turn(
            "I am planning to watch Doomsday movie with friends.",
            run_cold_path_inline=False,
            now_utc=datetime(2026, 12, 8, 8, 1, 0, tzinfo=UTC),
        )
        await engine.handle_user_turn(
            "The movie plan is cancelled.",
            run_cold_path_inline=False,
            now_utc=datetime(2026, 12, 8, 8, 2, 0, tzinfo=UTC),
        )

        # Turn 4 runs inline; causal barrier waits for Turn 1-3 FIFO queue to drain completely
        res4 = await engine.handle_user_turn(
            "What is my father's name?",
            run_cold_path_inline=True,
            now_utc=datetime(2026, 12, 8, 8, 3, 0, tzinfo=UTC),
        )
        assert res4.tool_calls_executed == 1
        assert "Rajesh" in res4.assistant_reply

        # Verify zero LIVE VAULT STATE leakage in any system prompt
        for prompt in fake_hot.seen_system_prompts:
            assert "LIVE VAULT STATE" not in prompt
            assert "Rajesh" not in prompt

        # Verify Turn 3 contradiction emitted proactive insight into engine.proactive_queue
        assert not engine.proactive_queue.empty()
        insight = await engine.proactive_queue.get()
        assert "Sir" in insight.message
    finally:
        await engine.shutdown()
