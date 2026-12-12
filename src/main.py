from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

try:
    import readline
except ImportError:  # pragma: no cover
    readline = None  # type: ignore[assignment]

from src.core.config import OnixSettings
from src.core.engine import OnixConversationEngine, split_sentences
from src.voice.tts import PiperTTSEngine

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def print_banner() -> None:
    banner = """
    ========================================================
       ██████╗ ███╗   ██╗██╗██╗  ██╗
      ██╔═══██╗████╗  ██║██║╚██╗██╔╝
      ██║   ██║██╔██╗ ██║██║ ╚███╔╝ 
      ██║   ██║██║╚██╗██║██║ ██╔██╗ 
      ╚██████╔╝██║ ╚████║██║██╔╝ ██╗
       ╚═════╝ ╚═╝  ╚═══╝╚═╝╚═╝  ╚═╝
    Optimal Neural Intelligence X-System
    ========================================================
    """
    print(banner)


def _speak_reply(tts: PiperTTSEngine | None, text: str) -> None:
    if tts is None or not text.strip():
        return
    for sentence in split_sentences(text.strip()):
        clean_s = sentence.strip()
        if clean_s:
            tts.enqueue(clean_s)


async def _proactive_listener(
    engine: OnixConversationEngine,
    tts: PiperTTSEngine | None,
    stop_event: asyncio.Event,
) -> None:
    """Safely emits queued proactive cold-path follow-ups after active speech & hot-path turns finish."""
    while not stop_event.is_set():
        try:
            insight = await asyncio.wait_for(engine.proactive_queue.get(), timeout=0.25)
        except TimeoutError:
            continue

        if tts is not None:
            await tts.wait_until_idle()

        async with engine.turn_lock:
            if stop_event.is_set():
                engine.proactive_queue.task_done()
                break
            await engine.record_proactive_message(insight)
            in_progress_line = (
                readline.get_line_buffer() if readline is not None else ""
            )
            sys.stdout.write(
                f"\r\033[KONIX: {insight.message}\n\nYou: {in_progress_line}"
            )
            sys.stdout.flush()
            _speak_reply(tts, insight.message)

        engine.proactive_queue.task_done()


async def _reminder_scheduler_loop(
    engine: OnixConversationEngine,
    stop_event: asyncio.Event,
    poll_interval_seconds: float = 10.0,
) -> None:
    """Polls scheduled open_loops every 10s for 5-minute pre-alerts and exact-time triggers."""
    while not stop_event.is_set():
        try:
            await engine.check_due_reminders()
        except Exception:
            logging.getLogger(__name__).exception("Reminder scheduler tick failed.")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_seconds)
        except TimeoutError:
            continue


async def run_onix() -> None:
    settings = OnixSettings.load(Path("config/settings.yaml"))
    engine = OnixConversationEngine(settings)
    tts = PiperTTSEngine(settings.voice) if settings.voice.enabled else None

    await engine.start()
    if tts is not None:
        tts.start()

    stop_event = asyncio.Event()
    proactive_task = asyncio.create_task(_proactive_listener(engine, tts, stop_event))
    reminder_task = asyncio.create_task(_reminder_scheduler_loop(engine, stop_event))

    print_banner()
    print("ONIX online. Type 'exit' or 'quit' to shut down.\n")
    try:
        while True:
            try:
                user_input = await asyncio.to_thread(input, "You: ")
            except (EOFError, KeyboardInterrupt):
                print()
                break

            clean_input = user_input.strip()
            if not clean_input:
                continue
            if clean_input.lower() in {"exit", "quit"}:
                break

            if tts is not None:
                tts.interrupt()

            t_start = time.perf_counter()
            first_token_sec: float | None = None
            leading_whitespace_stripped = False

            sys.stdout.write("ONIX: ")
            sys.stdout.flush()

            def _on_token(delta: str) -> None:
                nonlocal first_token_sec, leading_whitespace_stripped
                if not leading_whitespace_stripped:
                    delta = delta.lstrip()
                    if not delta:
                        return
                    leading_whitespace_stripped = True
                if first_token_sec is None:
                    first_token_sec = time.perf_counter() - t_start
                sys.stdout.write(delta)
                sys.stdout.flush()

            def _on_sentence(sentence: str) -> None:
                if tts is not None and sentence.strip():
                    tts.enqueue(sentence.strip())

            result = await engine.handle_user_turn(
                clean_input,
                on_token=_on_token,
                on_sentence=_on_sentence,
            )
            latency_sec = time.perf_counter() - t_start

            if not leading_whitespace_stripped and result.assistant_reply:
                sys.stdout.write(result.assistant_reply)
            sys.stdout.write("\n")

            ttft_label = (
                f"{first_token_sec:.2f}s"
                if first_token_sec is not None
                else f"{latency_sec:.2f}s"
            )
            tools_label = (
                f"{result.tool_calls_executed} ({', '.join(result.tool_names_called)})"
                if result.tool_names_called
                else "0"
            )
            print(
                f"      [TTFT: {ttft_label} | Total: {latency_sec:.2f}s | Tools: {tools_label}]\n"
            )
    finally:
        stop_event.set()
        reminder_task.cancel()
        proactive_task.cancel()
        await asyncio.gather(reminder_task, proactive_task, return_exceptions=True)
        if tts is not None:
            tts.shutdown()
        await engine.shutdown()
        print("ONIX vault flushed and offline.")


if __name__ == "__main__":
    asyncio.run(run_onix())
