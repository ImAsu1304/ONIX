from __future__ import annotations

import asyncio
import queue
import re
import threading
from typing import Final

import numpy as np
import sounddevice as sd
from piper import PiperVoice, SynthesisConfig

from src.core.config import VoiceConfig

_MARKDOWN_NOISE_RE: Final[re.Pattern[str]] = re.compile(r"[*`#_~]+|\[[^\]]*\]|\.{3,}")
_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+")


def sanitize_for_speech(text: str) -> str:
    cleaned = _MARKDOWN_NOISE_RE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class SentenceAccumulator:
    """Buffers streamed LLM tokens and emits complete sentences for low-latency TTS."""

    def __init__(self, min_chars: int = 18) -> None:
        self._buffer: str = ""
        self._min_chars: int = min_chars

    def push(self, token: str) -> list[str]:
        self._buffer += token
        if len(self._buffer) < self._min_chars:
            return []
        parts = _SENTENCE_SPLIT_RE.split(self._buffer)
        if len(parts) <= 1:
            return []
        complete, self._buffer = parts[:-1], parts[-1]
        return [s.strip() for s in complete if s.strip()]

    def flush(self) -> str | None:
        remainder = self._buffer.strip()
        self._buffer = ""
        return remainder if remainder else None


class PiperTTSEngine:
    """Thread-locked, streaming local Piper TTS playback engine."""

    def __init__(self, config: VoiceConfig) -> None:
        self._cfg = config
        self._voice: PiperVoice | None = None
        self._syn_config: SynthesisConfig | None = None
        self._synth_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._speech_queue: queue.Queue[str | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None

    def start(self) -> None:
        if not self._cfg.enabled:
            return
        self._voice = PiperVoice.load(
            str(self._cfg.model_path),
            config_path=str(self._cfg.config_path),
            use_cuda=False,
        )
        self._syn_config = SynthesisConfig(
            speaker_id=self._cfg.speaker_id,
            length_scale=self._cfg.length_scale,
            noise_scale=self._cfg.noise_scale,
            noise_w_scale=self._cfg.noise_w,
            normalize_audio=True,
        )
        self._worker_thread = threading.Thread(
            target=self._playback_worker,
            name="onix-piper-tts",
            daemon=True,
        )
        self._worker_thread.start()

    def enqueue(self, text: str) -> None:
        if not self._cfg.enabled or self._voice is None:
            return
        cleaned = sanitize_for_speech(text)
        if cleaned:
            self._cancel_event.clear()
            self._speech_queue.put(cleaned)

    def interrupt(self) -> None:
        """Immediately halts active playback and drains queued sentences."""
        self._cancel_event.set()
        while True:
            try:
                self._speech_queue.get_nowait()
                self._speech_queue.task_done()
            except queue.Empty:
                break

    async def wait_until_idle(self) -> None:
        if not self._cfg.enabled:
            return
        await asyncio.to_thread(self._speech_queue.join)

    def shutdown(self) -> None:
        if not self._cfg.enabled:
            return
        self.interrupt()
        self._speech_queue.put(None)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=3.0)

    def _playback_worker(self) -> None:
        assert self._voice is not None
        sample_rate: int = self._voice.config.sample_rate

        with sd.RawOutputStream(
            samplerate=sample_rate,
            blocksize=self._cfg.audio_blocksize,
            channels=1,
            dtype="int16",
        ) as out_stream:
            while True:
                utterance = self._speech_queue.get()
                if utterance is None:
                    self._speech_queue.task_done()
                    break
                try:
                    if not self._cancel_event.is_set():
                        self._synthesize_and_play(utterance, out_stream, sample_rate)
                finally:
                    self._speech_queue.task_done()

    def _synthesize_and_play(
        self,
        text: str,
        out_stream: sd.RawOutputStream,
        sample_rate: int,
    ) -> None:
        assert self._voice is not None
        silence_samples = int(self._cfg.sentence_silence * sample_rate)
        silence_bytes = np.zeros(silence_samples, dtype=np.int16).tobytes() if silence_samples > 0 else b""

        with self._synth_lock:
            chunks = list(self._voice.synthesize(text, syn_config=self._syn_config))
            for idx, chunk in enumerate(chunks):
                if self._cancel_event.is_set():
                    break
                if chunk.audio_int16_bytes:
                    out_stream.write(chunk.audio_int16_bytes)
                if idx < len(chunks) - 1 and silence_bytes and not self._cancel_event.is_set():
                    out_stream.write(silence_bytes)