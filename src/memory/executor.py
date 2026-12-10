from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from src.core.config import CognitiveConfig


@dataclass(frozen=True, slots=True)
class ToolInvocationSpec:
    step_id: str
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ToolStepOutcome:
    step_id: str
    tool_name: str
    wave_index: int
    batch_index: int
    success: bool
    output: str


ToolCallable = Callable[..., Awaitable[str]]


class DagBatchToolExecutor:
    """
    Executes mixed parallel + sequential tool graphs in topological waves,
    chunking each wave into fixed-size batches (default 4) with zero truncation.
    """

    def __init__(
        self,
        registry: dict[str, ToolCallable],
        config: CognitiveConfig,
    ) -> None:
        self._registry = registry
        self._cfg = config

    async def execute_plan(
        self, specs: list[ToolInvocationSpec]
    ) -> list[ToolStepOutcome]:
        if not specs:
            return []

        pending: dict[str, ToolInvocationSpec] = {s.step_id: s for s in specs}
        completed_outputs: dict[str, str] = {}
        outcomes: list[ToolStepOutcome] = []
        wave_index = 0

        while pending:
            wave_index += 1
            if wave_index > self._cfg.max_dag_waves:
                raise RuntimeError(
                    f"Tool DAG exceeded max_dag_waves={self._cfg.max_dag_waves}; aborting to prevent loop."
                )

            ready_steps = [
                spec
                for spec in pending.values()
                if all(dep in completed_outputs for dep in spec.depends_on)
            ]
            if not ready_steps:
                unresolved = list(pending.keys())
                raise ValueError(
                    f"Cyclic or unresolvable tool dependencies detected: {unresolved}"
                )

            # Chunk ready wave into fixed batches (e.g. 12 calls -> 4 + 4 + 4, zero trimming)
            batch_size = self._cfg.max_parallel_batch_size
            for batch_idx, offset in enumerate(
                range(0, len(ready_steps), batch_size), start=1
            ):
                chunk = ready_steps[offset : offset + batch_size]
                batch_results = await asyncio.gather(
                    *(
                        self._run_single_step(
                            spec, completed_outputs, wave_index, batch_idx
                        )
                        for spec in chunk
                    )
                )
                for res in batch_results:
                    outcomes.append(res)
                    completed_outputs[res.step_id] = res.output
                    pending.pop(res.step_id, None)

        return outcomes

    async def _run_single_step(
        self,
        spec: ToolInvocationSpec,
        completed_outputs: dict[str, str],
        wave_index: int,
        batch_index: int,
    ) -> ToolStepOutcome:
        fn = self._registry.get(spec.tool_name)
        if fn is None:
            return ToolStepOutcome(
                step_id=spec.step_id,
                tool_name=spec.tool_name,
                wave_index=wave_index,
                batch_index=batch_index,
                success=False,
                output=f"ERROR: Unknown memory tool '{spec.tool_name}'",
            )

        resolved_args = self._inject_prior_outputs(spec.args, completed_outputs)
        try:
            result_str = await fn(**resolved_args)
            return ToolStepOutcome(
                step_id=spec.step_id,
                tool_name=spec.tool_name,
                wave_index=wave_index,
                batch_index=batch_index,
                success=True,
                output=result_str,
            )
        except Exception as exc:
            return ToolStepOutcome(
                step_id=spec.step_id,
                tool_name=spec.tool_name,
                wave_index=wave_index,
                batch_index=batch_index,
                success=False,
                output=f"ERROR executing {spec.tool_name}: {exc}",
            )

    def _inject_prior_outputs(
        self,
        args: dict[str, Any],
        completed_outputs: dict[str, str],
    ) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        for key, val in args.items():
            if isinstance(val, str):
                rendered = val
                for step_id, out_text in completed_outputs.items():
                    rendered = rendered.replace(f"{{{{{step_id}.output}}}}", out_text)
                resolved[key] = rendered
            else:
                resolved[key] = val
        return resolved