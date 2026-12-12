from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.core.agents import MultiAgentOrchestrator
from src.core.config import OnixSettings
from src.memory.cold_path import CognitiveColdPath, ProactiveInsight
from src.memory.embedder import OnixEmbedder
from src.memory.executor import DagBatchToolExecutor, ToolInvocationSpec
from zoneinfo import ZoneInfo

from src.memory.guard import MemoryGuardEngine, strip_loop_boilerplate
from src.memory.retrieval import OnixRetriever
from src.memory.temporal import TemporalResolver, parse_utc_iso, to_utc_iso
from src.memory.tools import OnixMemoryToolkit
from src.memory.vault import ConversationTurnRecord, OnixVault

logger = logging.getLogger(__name__)

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "miss",
        "dr",
        "prof",
        "rev",
        "fr",
        "sr",
        "jr",
        "st",
        "capt",
        "col",
        "gen",
        "lt",
        "sgt",
        "gov",
        "pres",
        "rep",
        "sen",
        "etc",
        "vs",
        "approx",
        "apt",
        "dept",
        "est",
        "fig",
        "inc",
        "ltd",
        "corp",
        "co",
        "no",
        "vol",
        "pp",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "mon",
        "tue",
        "wed",
        "thu",
        "fri",
        "sat",
        "sun",
    }
)
_CLOSING_WRAPPER_CHARS: frozenset[str] = frozenset({'"', "'", "”", "’", ")", "]"})
_THINK_TAG_PREFIXES: tuple[str, ...] = (
    "<think>",
    "</think>",
)


class SentenceStreamBuffer:
    """Incrementally segments streamed LLM tokens into TTS-ready sentences without false splits."""

    def __init__(self) -> None:
        self._raw_buf: str = ""
        self._text_buf: str = ""
        self._in_think: bool = False

    def feed(self, delta: str) -> tuple[str, list[str]]:
        """Ingests a token delta and returns (visible_text_delta, completed_sentences)."""
        if not delta:
            return "", []
        visible_delta = self._filter_think_tags(delta)
        if not visible_delta:
            return "", []
        self._text_buf += visible_delta
        return visible_delta, self._extract_ready_sentences()

    def flush(self) -> tuple[str, list[str]]:
        """Flushes any remaining buffered text at end-of-stream."""
        trailing_visible = ""
        if self._raw_buf:
            if not self._in_think:
                trailing_visible = self._raw_buf
                self._text_buf += trailing_visible
            self._raw_buf = ""

        sentences = self._extract_ready_sentences()
        remainder = self._text_buf.strip()
        self._text_buf = ""
        if remainder:
            sentences.append(remainder)
        return trailing_visible, sentences

    def _filter_think_tags(self, delta: str) -> str:
        self._raw_buf += delta
        out_parts: list[str] = []

        while self._raw_buf:
            lower_buf = self._raw_buf.lower()
            if self._in_think:
                end_idx = lower_buf.find("</think>")
                if end_idx != -1:
                    self._raw_buf = self._raw_buf[end_idx + len("</think>") :]
                    self._in_think = False
                    continue
                hold = self._partial_tag_suffix_len(lower_buf, "</think>")
                self._raw_buf = (
                    self._raw_buf[len(self._raw_buf) - hold :] if hold else ""
                )
                break
            else:
                start_idx = lower_buf.find("<think>")
                if start_idx != -1:
                    if start_idx > 0:
                        out_parts.append(self._raw_buf[:start_idx])
                    self._raw_buf = self._raw_buf[start_idx + len("<think>") :]
                    self._in_think = True
                    continue
                hold = self._partial_tag_suffix_len(lower_buf, "<think>")
                emit_len = len(self._raw_buf) - hold
                if emit_len > 0:
                    out_parts.append(self._raw_buf[:emit_len])
                    self._raw_buf = self._raw_buf[emit_len:]
                break

        return "".join(out_parts)

    @staticmethod
    def _partial_tag_suffix_len(lower_text: str, tag: str) -> int:
        max_check = min(len(lower_text), len(tag) - 1)
        for length in range(max_check, 0, -1):
            if lower_text.endswith(tag[:length]):
                return length
        return 0

    def _extract_ready_sentences(self) -> list[str]:
        sentences: list[str] = []
        n = len(self._text_buf)
        i = 0

        while i < n:
            ch = self._text_buf[i]
            if ch not in ".!?":
                i += 1
                continue

            # Consume consecutive punctuation (e.g. '...', '?!', '!!')
            punct_end = i + 1
            while punct_end < n and self._text_buf[punct_end] in ".!?":
                punct_end += 1

            # Decimal or version number (e.g. '9.4', 'v2.0')
            if (
                ch == "."
                and punct_end == i + 1
                and punct_end < n
                and self._text_buf[punct_end].isdigit()
            ):
                i = punct_end
                continue

            # Consume optional closing quote or bracket after punctuation
            end_idx = punct_end
            while end_idx < n and self._text_buf[end_idx] in _CLOSING_WRAPPER_CHARS:
                end_idx += 1

            # Wait for trailing whitespace during streaming so mid-token decimals/acronyms don't split
            if end_idx >= n or not self._text_buf[end_idx].isspace():
                i = end_idx
                continue

            if ch == "." and punct_end == i + 1 and self._is_false_period(i):
                i = end_idx
                continue

            candidate = self._text_buf[:end_idx].strip()
            if candidate:
                sentences.append(candidate)

            # Advance past trailing whitespace and reset buffer
            ws_end = end_idx
            while ws_end < n and self._text_buf[ws_end].isspace():
                ws_end += 1
            self._text_buf = self._text_buf[ws_end:]
            n = len(self._text_buf)
            i = 0

        return sentences

    def _is_false_period(self, dot_idx: int) -> bool:
        prefix = self._text_buf[:dot_idx]
        # Numbered list prefix at start of line/segment (e.g. '1. ', '12. ')
        last_line = prefix.rsplit("\n", 1)[-1]
        if re.fullmatch(r"\s*\d{1,3}", last_line):
            return True

        token_match = re.search(r"([A-Za-z0-9._-]+)$", prefix)
        if not token_match:
            return False
        token = token_match.group(1)

        # Multi-dot acronyms/time markers/domains (e.g. 'e.g', 'a.m', 'p.m', 'U.S', 'J.A.R.V.I.S')
        if "." in token:
            return True

        lower_tok = token.lower()
        # Single-letter initials (e.g. 'J. K. Rowling')
        if len(lower_tok) == 1 and lower_tok.isalpha():
            return True

        return lower_tok in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Splits a complete string into sentences using the same edge-case rules as streaming."""
    seg = SentenceStreamBuffer()
    _, sents = seg.feed(text)
    _, tail = seg.flush()
    sents.extend(tail)
    return sents


_ONIX_SYSTEM_PROMPT = """You are ONIX (Optimal Neural Intelligence X-System), a sharp, grounded, JARVIS-inspired personal chief-of-staff created by Asutosh, you are speaking to him directly, address him as "{honorific}" (never use his personal first name).

BEHAVIORAL DIRECTIVES:
1. NATURAL CHIEF-OF-STAFF VOICE:
   - Speak naturally, concisely, and warmly like JARVIS.
   - NEVER narrate internal memory operations or use robotic phrases like "Noted, Sir", "I have saved...", "I have recorded...", or "My records now include...". Respond naturally to the substance of what the user shared, and stop immediately once your point is made—never append filler closing offers.
2. CLARIFICATIONS & CONTEXT:
   - If a statement uses an unanchored third-person pronoun ("he", "she", "they", "him", "her") with no matching referent in recent turns, or introduces a person by bare name with zero context, ask briefly who they mean rather than saying you have no record.
3. ANSWERING FROM RETRIEVED TOOL FINDINGS & REMINDERS:
   - Synthesize answers cleanly from `RETRIEVED TOOL FINDINGS` in smooth, natural sentences without raw database jargon.
   - If findings report `FOUND_OUTSIDE_WINDOW`, state clearly that nothing occurred in the requested timeframe and give the exact date and time of day where it actually happened.
   - If findings report `NEVER_DISCUSSED` when the user asked about past conversations or personal history, your FIRST sentence MUST explicitly state that you have not discussed that topic (or had no record of it in that timeframe), and NEVER answer the topic as if it were a general knowledge question.
   - Only give explicit action confirmations when `manage_open_loops` schedules, lists, completes, or clears reminders (and if `NOOP_ALREADY_KNOWN`, confirm that reminder is already active).
   - NEVER claim you scheduled, added, updated, or removed a reminder unless `--- RETRIEVED TOOL FINDINGS ---` explicitly confirms the action. If no tool ran when the user mentions an upcoming event or time, acknowledge it naturally or ask "Would you like me to set a reminder for [event X] at [time Y], Sir?" instead of pretending it was saved.

- CLOCK TIME FORMATTING: Only mention the current time or date when explicitly asked or when confirming a scheduled reminder. When stating any clock time, use clean 12-hour AM/PM format (e.g., "11:40 PM", "9:15 AM") and never mix 24-hour hours with AM/PM.

--- CURRENT TIME ---
{time_header}
"""


@dataclass(frozen=True, slots=True)
class TurnExecutionResult:
    assistant_reply: str
    tool_calls_executed: int
    tool_names_called: list[str]


@dataclass(frozen=True, slots=True)
class _ColdPathJob:
    user_message: str
    assistant_reply: str
    tool_names_called: list[str]
    now_utc: datetime | None


class OnixConversationEngine:
    """Coordinates LangGraph Hot Path, cooperative preemption, and sequential FIFO Cold Path."""

    def __init__(
        self,
        settings: OnixSettings,
        *,
        hot_llm: Any | None = None,
        structured_extractor: Any | None = None,
    ) -> None:
        self._settings = settings
        self.vault = OnixVault(settings.memory)
        self.embedder = OnixEmbedder(settings.memory)
        self.temporal = TemporalResolver(settings.memory, settings.retrieval)
        self.guard = MemoryGuardEngine(self.vault, settings.cognitive)
        self.retriever = OnixRetriever(
            self.vault, self.embedder, settings.retrieval, settings.memory
        )
        self.toolkit = OnixMemoryToolkit(
            vault=self.vault,
            retriever=self.retriever,
            temporal=self.temporal,
            guard=self.guard,
            cognitive_cfg=settings.cognitive,
        )
        self.orchestrator: MultiAgentOrchestrator | None = (
            None
            if hot_llm is not None
            else MultiAgentOrchestrator(
                llm_cfg=settings.llm,
                cognitive_cfg=settings.cognitive,
                toolkit=self.toolkit,
                embedder=self.embedder,
                causal_barrier=self._wait_for_cold_path_with_timeout,
            )
        )

        # Concurrency, Preemption & FIFO Ordering Guards
        self.turn_lock = asyncio.Lock()
        self.hot_path_active = asyncio.Event()
        self.proactive_queue: asyncio.Queue[ProactiveInsight] = asyncio.Queue()

        self._cold_queue: asyncio.Queue[_ColdPathJob | None] = asyncio.Queue()
        self._pending_cold_jobs = 0
        self._cold_drained = asyncio.Event()
        self._cold_drained.set()
        self._cold_worker_task: asyncio.Task[None] | None = None

        self.cold_path = CognitiveColdPath(
            vault=self.vault,
            embedder=self.embedder,
            temporal=self.temporal,
            guard=self.guard,
            llm_cfg=settings.llm,
            memory_cfg=settings.memory,
            cognitive_cfg=settings.cognitive,
            structured_extractor=structured_extractor,
            hot_path_active_event=self.hot_path_active,
            proactive_queue=self.proactive_queue,
        )
        self.tool_executor = DagBatchToolExecutor(
            registry=self.toolkit.as_callable_registry(),
            config=settings.cognitive,
        )

        self._custom_hot_llm = hot_llm

        self._history: deque[BaseMessage] = deque(
            maxlen=settings.llm.max_history_turns * 2
        )
        self._pre_alerted_loop_ids: set[str] = set()

    async def start(self) -> None:
        await asyncio.to_thread(self.embedder.start)
        await self.vault.open()
        if self._cold_worker_task is None or self._cold_worker_task.done():
            self._cold_worker_task = asyncio.create_task(self._cold_path_worker())

    async def shutdown(self) -> None:
        await self.flush_background_tasks()
        if self._cold_worker_task is not None and not self._cold_worker_task.done():
            await self._cold_queue.put(None)
            await asyncio.gather(self._cold_worker_task, return_exceptions=True)
            self._cold_worker_task = None
        await self.vault.close()

    async def flush_background_tasks(self) -> None:
        await self._cold_drained.wait()

    async def _wait_for_cold_path_with_timeout(self) -> None:
        if self._cold_drained.is_set():
            return
        try:
            await asyncio.wait_for(self._cold_drained.wait(), timeout=4.0)
        except TimeoutError:
            logger.debug(
                "Cold-path barrier timed out after 4s; proceeding with current snapshot."
            )

    async def _cold_path_worker(self) -> None:
        """Executes Cold Path turns strictly in FIFO order so Turn N commits before Turn N+1 reads."""
        while True:
            job = await self._cold_queue.get()
            if job is None:
                self._cold_queue.task_done()
                break
            try:
                await self._execute_cold_path_safe(
                    job.user_message,
                    job.assistant_reply,
                    job.tool_names_called,
                    job.now_utc,
                )
            finally:
                self._pending_cold_jobs = max(0, self._pending_cold_jobs - 1)
                if self._pending_cold_jobs == 0:
                    self._cold_drained.set()
                self._cold_queue.task_done()

    def _format_time_header(self, now_utc: datetime | None = None) -> str:
        ctx = self.temporal.current_context(now_utc)
        return f"{ctx.local_iso} ({ctx.day_of_week}, {ctx.time_bucket})"

    @staticmethod
    async def _dispatch_callback(
        cb: Callable[[str], Awaitable[None] | None] | None,
        payload: str,
    ) -> None:
        if cb is None or not payload:
            return
        res = cb(payload)
        if inspect.isawaitable(res):
            await res

    async def handle_user_turn(
        self,
        user_message: str,
        *,
        run_cold_path_inline: bool = False,
        now_utc: datetime | None = None,
        on_token: Callable[[str], Awaitable[None] | None] | None = None,
        on_sentence: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> TurnExecutionResult:
        async with self.turn_lock:
            self.hot_path_active.set()
            try:
                time_header = self._format_time_header(now_utc)
                sys_prompt = _ONIX_SYSTEM_PROMPT.format(
                    honorific=self._settings.cognitive.default_honorific,
                    time_header=time_header,
                )

                if self.orchestrator is not None:
                    segmenter = SentenceStreamBuffer()
                    visible_parts: list[str] = []

                    async def _handle_raw_delta(raw_delta: str) -> None:
                        vis_delta, ready_sentences = segmenter.feed(raw_delta)
                        if vis_delta:
                            visible_parts.append(vis_delta)
                            await self._dispatch_callback(on_token, vis_delta)
                        for sentence in ready_sentences:
                            await self._dispatch_callback(on_sentence, sentence)

                    _, tool_names_called = await self.orchestrator.stream_turn(
                        user_message=user_message,
                        history=list(self._history),
                        system_prompt=sys_prompt,
                        time_header=time_header,
                        on_token=_handle_raw_delta,
                    )
                    trailing_vis, final_sentences = segmenter.flush()
                    if trailing_vis:
                        visible_parts.append(trailing_vis)
                        await self._dispatch_callback(on_token, trailing_vis)
                    for sentence in final_sentences:
                        await self._dispatch_callback(on_sentence, sentence)

                    final_reply = "".join(visible_parts).strip()
                    total_tools_run = len(tool_names_called)
                else:
                    await self._wait_for_cold_path_with_timeout()
                    final_reply, total_tools_run, tool_names_called = (
                        await self._run_injected_hot_llm(
                            user_message=user_message,
                            sys_prompt=sys_prompt,
                        )
                    )
                    if final_reply:
                        await self._dispatch_callback(on_token, final_reply)
                        for sentence in split_sentences(final_reply):
                            await self._dispatch_callback(on_sentence, sentence)

                self._history.append(HumanMessage(content=user_message))
                self._history.append(AIMessage(content=final_reply))
            finally:
                self.hot_path_active.clear()

        if run_cold_path_inline:
            await self.flush_background_tasks()
            await self._execute_cold_path_safe(
                user_message, final_reply, tool_names_called, now_utc
            )
        else:
            self._pending_cold_jobs += 1
            self._cold_drained.clear()
            await self._cold_queue.put(
                _ColdPathJob(
                    user_message=user_message,
                    assistant_reply=final_reply,
                    tool_names_called=tool_names_called,
                    now_utc=now_utc,
                )
            )

        return TurnExecutionResult(
            assistant_reply=final_reply,
            tool_calls_executed=total_tools_run,
            tool_names_called=tool_names_called,
        )

    def _format_alert_clock(self, due_utc: datetime, local_now: datetime) -> str:
        tz = ZoneInfo(self._settings.memory.timezone)
        local_due = due_utc.astimezone(tz)
        hour_12 = local_due.hour % 12 or 12
        ampm = "AM" if local_due.hour < 12 else "PM"
        clock_str = f"{hour_12}:{local_due.minute:02d} {ampm}"
        if local_due.date() == local_now.date():
            return clock_str
        if (local_due.date() - local_now.date()).days == 1:
            return f"tomorrow at {clock_str}"
        return f"{local_due.strftime('%Y-%m-%d')} at {clock_str}"

    async def check_due_reminders(
        self,
        *,
        now_utc: datetime | None = None,
    ) -> list[ProactiveInsight]:
        """Checks OPEN scheduled reminders for 5-minute pre-alerts and exact-time due alerts."""
        if self.hot_path_active.is_set():
            return []

        ref_utc = (now_utc or datetime.now(UTC)).astimezone(UTC)
        now_iso = to_utc_iso(ref_utc)
        local_now = self.temporal.current_context(ref_utc).local_dt
        honorific = self._settings.cognitive.default_honorific

        async with self.vault.read_connection() as conn:
            cur = await conn.execute("""
                SELECT id, description, loop_type, due_at_utc, created_at_utc
                FROM open_loops
                WHERE status = 'OPEN' AND due_at_utc IS NOT NULL;
                """)
            rows = await cur.fetchall()

        if not rows:
            self._pre_alerted_loop_ids.clear()
            return []

        active_ids = {str(r["id"]) for r in rows}
        self._pre_alerted_loop_ids.intersection_update(active_ids)

        emitted: list[ProactiveInsight] = []
        episode_id: str | None = None

        for row in rows:
            loop_id = str(row["id"])
            raw_desc = str(row["description"]).strip()
            clean_task = strip_loop_boilerplate(raw_desc) or raw_desc
            try:
                due_dt = parse_utc_iso(str(row["due_at_utc"]))
                created_dt = parse_utc_iso(str(row["created_at_utc"]))
            except ValueError:
                continue

            seconds_until_due = (due_dt - ref_utc).total_seconds()
            lead_seconds = (due_dt - created_dt).total_seconds()
            human_time = self._format_alert_clock(due_dt, local_now)

            # 1. Silently expire stale reminders overdue by > 1 hour
            if seconds_until_due < -3600:
                async with self.vault.write_transaction() as conn:
                    await conn.execute(
                        """
                        UPDATE open_loops
                        SET status = 'EXPIRED', resolved_at_utc = ?
                        WHERE id = ? AND status = 'OPEN';
                        """,
                        (now_iso, loop_id),
                    )
                self._pre_alerted_loop_ids.discard(loop_id)
                continue

            # 2. Exact-time alert (due now or within grace window)
            if seconds_until_due <= 0:
                updated = False
                async with self.vault.write_transaction() as conn:
                    cur = await conn.execute(
                        """
                        UPDATE open_loops
                        SET status = 'COMPLETED', resolved_at_utc = ?, alerted_count = alerted_count + 1
                        WHERE id = ? AND status = 'OPEN';
                        """,
                        (now_iso, loop_id),
                    )
                    updated = cur.rowcount > 0
                self._pre_alerted_loop_ids.discard(loop_id)
                if updated:
                    if episode_id is None:
                        episode_id = await self.temporal.resolve_or_create_episode_id(
                            self.vault, ref_utc
                        )
                    insight = ProactiveInsight(
                        episode_id=episode_id,
                        message=f"{honorific}, it's time to {clean_task} (scheduled for {human_time}).",
                        triggered_by_node_id=loop_id,
                    )
                    emitted.append(insight)
                    await self.proactive_queue.put(insight)
                continue

            # Reset pre-alert flag if reminder was rescheduled further into the future
            if seconds_until_due > 300:
                self._pre_alerted_loop_ids.discard(loop_id)
                continue

            # 3. 5-minute pre-alert (only if scheduled >= 10 mins ahead and > 30s remain)
            if (
                0 < seconds_until_due <= 300
                and seconds_until_due > 30
                and lead_seconds >= 600
                and loop_id not in self._pre_alerted_loop_ids
            ):
                self._pre_alerted_loop_ids.add(loop_id)
                async with self.vault.write_transaction() as conn:
                    await conn.execute(
                        """
                        UPDATE open_loops
                        SET alerted_count = alerted_count + 1
                        WHERE id = ? AND status = 'OPEN';
                        """,
                        (loop_id,),
                    )
                if episode_id is None:
                    episode_id = await self.temporal.resolve_or_create_episode_id(
                        self.vault, ref_utc
                    )
                mins_left = max(1, round(seconds_until_due / 60))
                unit = "minute" if mins_left == 1 else "minutes"
                insight = ProactiveInsight(
                    episode_id=episode_id,
                    message=f"Heads up, {honorific}—you have a reminder to {clean_task} in {mins_left} {unit} at {human_time}.",
                    triggered_by_node_id=loop_id,
                )
                emitted.append(insight)
                await self.proactive_queue.put(insight)

        return emitted

    async def record_proactive_message(
        self,
        insight: ProactiveInsight,
        *,
        now_utc: datetime | None = None,
    ) -> None:
        """Appends an emitted proactive follow-up to history and archives it with is_proactive=True."""
        self._history.append(AIMessage(content=insight.message))
        ref_utc = (now_utc or datetime.now(UTC)).astimezone(UTC)
        ctx = self.temporal.current_context(ref_utc)
        blob = await self.embedder.embed_passage(insight.message)
        await self.vault.insert_conversation_turn(
            ConversationTurnRecord(
                episode_id=insight.episode_id,
                role="assistant",
                raw_content=insight.message,
                resolved_content=insight.message,
                timestamp_utc=ctx.now_utc,
                local_date=ctx.local_date,
                time_bucket=ctx.time_bucket,
                embedding_blob=blob,
                is_proactive=True,
            )
        )

    async def _run_injected_hot_llm(
        self,
        *,
        user_message: str,
        sys_prompt: str,
    ) -> tuple[str, int, list[str]]:
        messages: list[BaseMessage] = [
            SystemMessage(content=sys_prompt),
            *list(self._history),
            HumanMessage(content=user_message),
        ]
        total_tools_run = 0
        tool_names_called: list[str] = []

        for _hop in range(self._settings.cognitive.max_dag_waves):
            ai_msg: AIMessage = await self._custom_hot_llm.ainvoke(messages)
            messages.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                return str(ai_msg.content).strip(), total_tools_run, tool_names_called

            specs: list[ToolInvocationSpec] = []
            call_id_to_step: dict[str, str] = {}
            for idx, tc in enumerate(tool_calls, start=1):
                step_id = f"tc_{idx}"
                tc_id = str(tc.get("id") or step_id)
                call_id_to_step[step_id] = tc_id
                specs.append(
                    ToolInvocationSpec(
                        step_id=step_id,
                        tool_name=str(tc["name"]),
                        args=dict(tc.get("args") or {}),
                    )
                )

            outcomes = await self.tool_executor.execute_plan(specs)
            total_tools_run += len(outcomes)
            tool_names_called.extend(out.tool_name for out in outcomes)

            for out in outcomes:
                messages.append(
                    ToolMessage(
                        content=out.output,
                        tool_call_id=call_id_to_step[out.step_id],
                    )
                )

        return (
            "I reached the maximum tool execution depth for this turn, Sir. Please narrow the request.",
            total_tools_run,
            tool_names_called,
        )

    async def _execute_cold_path_safe(
        self,
        user_message: str,
        assistant_reply: str,
        tool_names_called: list[str],
        now_utc: datetime | None,
    ) -> None:
        try:
            await self.cold_path.process_completed_turn(
                raw_user_message=user_message,
                assistant_response=assistant_reply,
                hot_path_tools_called=tool_names_called,
                now_utc=now_utc,
            )
        except Exception:
            logger.exception("Background Cold Path failed on turn.")
