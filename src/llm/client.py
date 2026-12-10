from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.core.config import LLMConfig


@dataclass(frozen=True, slots=True)
class StreamDelta:
    kind: Literal["thinking", "content"]
    text: str


class OnixLLMClient:
    """Async LangChain ChatOllama wrapper with runtime SystemMessage and reasoning toggle."""

    def __init__(
        self,
        config: LLMConfig,
        runtime_prompt_path: Path = Path("config/prompts/runtime_system.md"),
    ) -> None:
        self._cfg = config
        self._llm = ChatOllama(
            model=config.model,
            base_url=config.host,
            temperature=config.temperature,
            reasoning=config.default_think,
            client_kwargs={"timeout": config.timeout_seconds},
        )
        self._runtime_prompt = self._load_runtime_prompt(runtime_prompt_path)
        self._history: list[BaseMessage] = []

    @staticmethod
    def _load_runtime_prompt(path: Path) -> str:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Runtime system prompt missing: {resolved}")
        return resolved.read_text(encoding="utf-8").strip()

    @property
    def model(self) -> ChatOllama:
        return self._llm

    @property
    def history(self) -> list[BaseMessage]:
        return list(self._history)

    def reset_history(self) -> None:
        self._history.clear()

    async def stream_turn(
        self,
        user_text: str,
        *,
        think: bool,
    ) -> AsyncIterator[StreamDelta]:
        self._history.append(HumanMessage(content=user_text))
        self._trim_history()

        messages: list[BaseMessage] = [
            SystemMessage(content=self._runtime_prompt),
            *self._history,
        ]

        assistant_chunks: list[str] = []

        async for chunk in self._llm.astream(messages, reasoning=think):
            reasoning_text = chunk.additional_kwargs.get("reasoning_content")
            if isinstance(reasoning_text, str) and reasoning_text:
                yield StreamDelta(kind="thinking", text=reasoning_text)

            if isinstance(chunk.content, str) and chunk.content:
                assistant_chunks.append(chunk.content)
                yield StreamDelta(kind="content", text=chunk.content)

        full_reply = "".join(assistant_chunks).strip()
        if full_reply:
            self._history.append(AIMessage(content=full_reply))
            self._trim_history()

    def _trim_history(self) -> None:
        max_msgs = self._cfg.max_history_turns * 2
        if len(self._history) > max_msgs:
            self._history = self._history[-max_msgs:]