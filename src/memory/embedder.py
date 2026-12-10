from __future__ import annotations

import asyncio
import struct
import threading
from typing import Final

import numpy as np
from fastembed import TextEmbedding

from src.core.config import MemoryConfig

_BGE_QUERY_PREFIX: Final[str] = "Represent this sentence for searching relevant passages: "


def serialize_float32(vector: list[float] | np.ndarray) -> bytes:
    """Packs a 1D float32 vector into little-endian bytes for sqlite-vec."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D embedding vector, got shape {arr.shape}")
    return struct.pack(f"<{arr.shape[0]}f", *arr.tolist())


class OnixEmbedder:
    """Thread-safe CPU-pinned ONNX embedding engine (zero VRAM footprint)."""

    def __init__(self, config: MemoryConfig) -> None:
        self._cfg = config
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self._cfg.embedding_cache_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if self._model is None:
                self._model = TextEmbedding(
                    model_name=self._cfg.embedding_model,
                    cache_dir=str(self._cfg.embedding_cache_dir),
                    providers=["CPUExecutionProvider"],
                )

    def _encode_sync(self, texts: list[str]) -> list[np.ndarray]:
        if self._model is None:
            self.start()
        assert self._model is not None
        with self._lock:
            vectors = list(self._model.embed(texts))
        for vec in vectors:
            if vec.shape[0] != self._cfg.embedding_dim:
                raise ValueError(
                    f"Embedding dim mismatch: expected {self._cfg.embedding_dim}, got {vec.shape[0]}"
                )
        return vectors

    async def embed_passage(self, text: str) -> bytes:
        vectors = await asyncio.to_thread(self._encode_sync, [text])
        return serialize_float32(vectors[0])

    async def embed_query(self, query: str) -> bytes:
        prefixed = f"{_BGE_QUERY_PREFIX}{query}"
        vectors = await asyncio.to_thread(self._encode_sync, [prefixed])
        return serialize_float32(vectors[0])