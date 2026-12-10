from __future__ import annotations

from pathlib import Path

import pytest

from src.core.config import MemoryConfig
from src.memory.embedder import OnixEmbedder


@pytest.fixture(scope="session")
def shared_emb_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("shared_bge_cache")


@pytest.fixture(scope="session")
def shared_embedder(shared_emb_cache_dir: Path) -> OnixEmbedder:
    cfg = MemoryConfig(embedding_cache_dir=shared_emb_cache_dir)
    embedder = OnixEmbedder(cfg)
    embedder.start()
    return embedder