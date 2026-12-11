from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Literal

from langchain_core.tools import StructuredTool

from src.core.config import CognitiveConfig
from src.memory.executor import ToolCallable
from src.memory.guard import (
    MemoryGuardEngine,
    canonical_loop_text,
    classify_loop_pair,
    extract_numeric_tokens,
    extract_proper_entity_tokens,
    similarity_ratio,
)
from src.memory.retrieval import OnixRetriever
from src.memory.temporal import TemporalResolver, to_utc_iso
from src.memory.vault import OnixVault


class OnixMemoryToolkit:
    """Strict 4-tool Path B toolkit for historical search, timeline slicing, frequency counts, and reminders."""

    def __init__(
        self,
        *,
        vault: OnixVault,
        retriever: OnixRetriever,
        temporal: TemporalResolver,
        guard: MemoryGuardEngine,
        cognitive_cfg: CognitiveConfig,
    ) -> None:
        self._vault = vault
        self._retriever = retriever
        self._temporal = temporal
        self._guard = guard
        self._cog_cfg = cognitive_cfg

    async def recall_conversations(self, query: str, time_expression: str = "") -> str:
        """READ-ONLY semantic and keyword search over the historical conversation archive and active memory nodes. Returns matching past dialogue episodes with exact local dates and timestamps. Precondition: Invoke whenever the user asks about past discussions, stored facts (e.g. family names, preferences, projects, people), or whether a topic was ever discussed."""
        window = (
            self._temporal.resolve_expression(time_expression)
            if time_expression.strip()
            else None
        )
        result = await self._retriever.hybrid_search(query, window=window)

        if result.status == "NEVER_DISCUSSED":
            return f"STATUS: NEVER_DISCUSSED | No past discussion found matching '{query}'."

        header = f"STATUS: {result.status} | MATCHED_RING: {result.matched_ring}"
        if result.status == "FOUND_OUTSIDE_WINDOW" and result.requested_window:
            header += (
                f" | NOTE: Nothing matched inside requested '{result.requested_window.label}', "
                f"found on {result.episodes[0].local_date} ({result.episodes[0].time_bucket})."
            )

        ep_blocks: list[str] = [header]
        for ep in result.episodes:
            top_turns = sorted(
                sorted(ep.turns, key=lambda t: t.rrf_score, reverse=True)[:3],
                key=lambda t: t.timestamp_utc,
            )
            turn_lines = [
                f"    [{self._temporal.format_utc_to_local(t.timestamp_utc)} | {t.role}]: {t.content}"
                for t in top_turns
            ]
            ep_blocks.append(
                f"  Episode ({ep.local_date} {ep.time_bucket}):\n"
                + "\n".join(turn_lines)
            )
        return "\n".join(ep_blocks)

    async def check_chronological_window(self, time_expression: str = "") -> str:
        """READ-ONLY chronological slice over past conversation sessions for a specific date or time window (e.g. 'yesterday evening at 6', '5th December', 'last week'). Precondition: Invoke when the user asks what was discussed during a specific timeframe without a narrow topic query."""
        window = (
            self._temporal.resolve_expression(time_expression)
            if time_expression.strip()
            else None
        )
        clusters = await self._retriever.chronological_lookup(window=window)
        if not clusters:
            return "STATUS: EMPTY_WINDOW | No conversation turns recorded in that timeframe."

        blocks: list[str] = []
        for ep in clusters:
            lines = [
                f"    [{self._temporal.format_utc_to_local(t.timestamp_utc)} | {t.role}]: {t.content}"
                for t in ep.turns
            ]
            blocks.append(
                f"  Episode ({ep.local_date} {ep.time_bucket}):\n" + "\n".join(lines)
            )
        return "\n".join(blocks)

    async def count_topic_mentions(self, term: str, time_expression: str = "") -> str:
        """READ-ONLY exact frequency aggregation (SQL COUNT) over past user messages. Returns total matching messages, distinct sessions, and counts by date. Precondition: Invoke only when exact mention counts are requested."""
        window = (
            self._temporal.resolve_expression(time_expression)
            if time_expression.strip()
            else None
        )
        agg = await self._retriever.aggregate_mentions(term, window=window)
        breakdown = ", ".join(f"{d}: {c}" for d, c in agg.by_local_date) or "none"
        return (
            f"Term '{agg.term}': {agg.total_matching_messages} matching user messages "
            f"across {agg.distinct_episodes} sessions (by date: {breakdown})."
        )

    async def manage_open_loops(
        self,
        action: Literal["LIST", "ADD", "COMPLETE", "CLEAR_ALL"],
        description: str = "",
        time_expression: str = "",
        loop_type: Literal["COMMITMENT", "REMINDER", "DEADLINE"] = "REMINDER",
    ) -> str:
        """READ/WRITE manager for persistent scheduled reminders, deadlines, and commitments in the open_loops table. Actions: LIST, ADD, COMPLETE (mark/clear/remove a specific reminder by description), CLEAR_ALL (clear/dismiss all active reminders and commitments). Pass ONLY the user's raw natural date/time phrase (e.g. '7:14 PM', 'tonight', 'at 8 o'clock', 'tomorrow 9 am', 'in 20 minutes') into time_expression. NEVER convert times to UTC or ISO timestamps yourself."""
        if action == "LIST":
            async with self._vault.read_connection() as conn:
                cur = await conn.execute("""
                    SELECT id, loop_type, description, due_at_utc, priority
                    FROM open_loops
                    WHERE status IN ('OPEN', 'SNOOZED')
                    ORDER BY priority ASC, due_at_utc ASC NULLS LAST;
                    """)
                rows = await cur.fetchall()
            if not rows:
                return "No active reminders or open commitments."
            lines = [
                f"  - {r['description']} ({r['loop_type'].lower()}, due: {self._temporal.format_utc_to_local(r['due_at_utc'])})"
                for r in rows
            ]
            return "Active reminders and commitments:\n" + "\n".join(lines)

        if action == "ADD":
            resolved_due = self._temporal.resolve_due_timestamp(time_expression)
            res = await self._guard.upsert_open_loop(
                description=description,
                loop_type=loop_type,
                due_at_utc=resolved_due,
            )
            due_label = self._temporal.format_utc_to_local(resolved_due)
            if res.outcome == "NOOP_ALREADY_KNOWN":
                return f"NOOP_ALREADY_KNOWN: Reminder '{description.strip()}' is already active (due: {due_label})."
            if res.outcome in ("APPLIED", "SUPERSEDED_AND_APPLIED"):
                return f"Scheduled {loop_type.lower()}: '{description.strip()}' (due: {due_label})."
            return res.message

        now_iso = to_utc_iso(datetime.now(UTC))
        target_canon = canonical_loop_text(description)

        if action == "CLEAR_ALL" or target_canon in {
            "",
            "all",
            "all active",
            "everything",
        }:
            async with self._vault.write_transaction() as conn:
                cur = await conn.execute(
                    """
                    UPDATE open_loops
                    SET status = 'DISMISSED', resolved_at_utc = ?
                    WHERE status IN ('OPEN', 'SNOOZED');
                    """,
                    (now_iso,),
                )
                cleared_count = cur.rowcount
            if cleared_count == 0:
                return "No active reminders or commitments to clear."
            return f"Cleared {cleared_count} active reminder(s)/commitment(s)."

        raw_target_tokens = set(re.findall(r"[a-z0-9]+", target_canon))
        target_tokens = (
            raw_target_tokens - {"the", "a", "an", "my"} or raw_target_tokens
        )
        target_nums = extract_numeric_tokens(target_canon)
        target_entities = extract_proper_entity_tokens(description)

        def _tokens_match(q_tokens: set[str], cand_tokens: set[str]) -> bool:
            if not q_tokens or not cand_tokens:
                return False
            for q_tok in q_tokens:
                if q_tok in cand_tokens:
                    continue
                if len(q_tok) < 5:
                    return False
                if not any(
                    len(c_tok) >= 5 and similarity_ratio(q_tok, c_tok) >= 0.82
                    for c_tok in cand_tokens
                ):
                    return False
            return True

        async with self._vault.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT id, description FROM open_loops WHERE status IN ('OPEN', 'SNOOZED');"
            )
            rows = await cur.fetchall()

            matched = []
            for r in rows:
                r_desc = str(r["description"])
                if classify_loop_pair(r_desc, description) == "EXACT_DUP":
                    matched.append(r)
                    continue
                r_canon = canonical_loop_text(r_desc)
                if target_nums and extract_numeric_tokens(r_canon) != target_nums:
                    continue
                if target_entities and not target_entities.issubset(
                    extract_proper_entity_tokens(r_desc)
                ):
                    continue
                r_tokens = set(re.findall(r"[a-z0-9]+", r_canon))
                if _tokens_match(target_tokens, r_tokens) or (
                    similarity_ratio(r_canon, target_canon) >= 0.80
                ):
                    matched.append(r)

            if not matched:
                return f"NOT_FOUND: No active reminder or commitment matching '{description}'."
            if len(matched) > 1:
                options = "; ".join(str(r["description"]) for r in matched)
                return f"Multiple active reminders match '{description}': [{options}]. Ask which specific one to complete."

            target_row = matched[0]
            await conn.execute(
                "UPDATE open_loops SET status = 'COMPLETED', resolved_at_utc = ? WHERE id = ?;",
                (now_iso, str(target_row["id"])),
            )
        return f"Completed reminder: '{target_row['description']}'."

    def as_callable_registry(self) -> dict[str, ToolCallable]:
        return {
            "recall_conversations": self.recall_conversations,
            "check_chronological_window": self.check_chronological_window,
            "count_topic_mentions": self.count_topic_mentions,
            "manage_open_loops": self.manage_open_loops,
        }

    def as_recall_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool.from_function(coroutine=self.recall_conversations),
            StructuredTool.from_function(coroutine=self.check_chronological_window),
            StructuredTool.from_function(coroutine=self.count_topic_mentions),
        ]

    def as_task_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool.from_function(coroutine=self.manage_open_loops),
        ]

    def as_langchain_tools(self) -> list[StructuredTool]:
        return [*self.as_recall_tools(), *self.as_task_tools()]
