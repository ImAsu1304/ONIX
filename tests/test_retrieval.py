from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.core.config import MemoryConfig, RetrievalConfig
from src.memory.embedder import OnixEmbedder
from src.memory.retrieval import OnixRetriever
from src.memory.temporal import TemporalResolver
from src.memory.vault import ConversationTurnRecord, OnixVault


@pytest.mark.asyncio
async def test_temporal_stt_spoken_clocks_rollover_and_late_night_crossover() -> None:
    mem_cfg = MemoryConfig(timezone="Asia/Kolkata")
    ret_cfg = RetrievalConfig()
    resolver = TemporalResolver(mem_cfg, ret_cfg)

    # 1. Late-night crossover: 12:15 AM IST Dec 8 -> 18:45 UTC Dec 7
    late_night_utc = datetime(2026, 12, 7, 18, 45, 0, tzinfo=UTC)
    ctx = resolver.current_context(late_night_utc)
    assert ctx.time_bucket == "LATE_NIGHT"
    assert ctx.is_late_night_crossover is True

    win_tonight = resolver.resolve_expression("earlier tonight", now_utc=late_night_utc)
    assert win_tonight.label == "rolling_waking_session_crossover"
    assert win_tonight.start_utc == "2026-12-07T10:45:00Z"
    assert win_tonight.end_utc == "2026-12-07T18:45:00Z"

    # 2. STT spoken clock times & relative offsets
    # Base time: 2026-12-08 15:00 IST (09:30 UTC)
    afternoon_utc = datetime(2026, 12, 8, 9, 30, 0, tzinfo=UTC)

    # "half past 8" -> 8:30 AM already passed today, smart forward rollover -> 20:30 IST (15:00 UTC)
    due_half_past = resolver.resolve_due_timestamp("half past 8", now_utc=afternoon_utc)
    assert due_half_past == "2026-12-08T15:00:00Z"

    # "quarter to 6" -> 17:45 IST (12:15 UTC)
    due_quarter_to = resolver.resolve_due_timestamp(
        "quarter to 6", now_utc=afternoon_utc
    )
    assert due_quarter_to == "2026-12-08T12:15:00Z"

    # "in twenty five minutes" -> 15:25 IST (09:55 UTC)
    due_rel = resolver.resolve_due_timestamp(
        "in twenty five minutes", now_utc=afternoon_utc
    )
    assert due_rel == "2026-12-08T09:55:00Z"

    # 3. Narrowed clock window: "yesterday evening at 6" -> [16:30, 19:30] IST on Dec 7
    win_narrow = resolver.resolve_expression(
        "yesterday evening at 6", now_utc=afternoon_utc
    )
    assert "18:00" in win_narrow.label
    assert win_narrow.start_utc == "2026-12-07T11:00:00Z"
    assert win_narrow.end_utc == "2026-12-07T14:00:00Z"


@pytest.mark.asyncio
async def test_four_ring_expansion_relevance_gate_and_sql_counts(
    tmp_path: Path,
    shared_emb_cache_dir: Path,
    shared_embedder: OnixEmbedder,
) -> None:
    mem_cfg = MemoryConfig(
        db_path=tmp_path / "retrieval_vault.db",
        embedding_cache_dir=shared_emb_cache_dir,
        timezone="Asia/Kolkata",
    )
    ret_cfg = RetrievalConfig()
    vault = OnixVault(mem_cfg)
    await vault.open()

    resolver = TemporalResolver(mem_cfg, ret_cfg)
    retriever = OnixRetriever(vault, shared_embedder, ret_cfg, mem_cfg)

    try:
        seed_turns = [
            (
                "ep_morning",
                "user",
                "Let's discuss black hole event horizons and Hawking radiation.",
                "2026-12-04T04:30:00Z",
                "2026-12-04",
                "MORNING",
            ),
            (
                "ep_evening",
                "user",
                "SpaceX Starship orbital launch window opens tonight.",
                "2026-12-04T15:30:00Z",
                "2026-12-04",
                "EVENING",
            ),
            (
                "ep_archive",
                "user",
                "We designed the custom CUDA Triton kernel architecture for sparse attention.",
                "2025-09-26T08:00:00Z",
                "2025-09-26",
                "AFTERNOON",
            ),
        ]
        for idx in range(12):
            day = f"2026-11-{(idx % 20) + 1:02d}"
            seed_turns.append(
                (
                    f"ep_gym_{idx}",
                    "user",
                    f"Finished heavy leg day workout at the gym session {idx + 1}.",
                    f"{day}T02:00:00Z",
                    day,
                    "MORNING",
                )
            )

        for ep_id, role, text, ts_utc, ldate, bucket in seed_turns:
            blob = await shared_embedder.embed_passage(text)
            await vault.insert_conversation_turn(
                ConversationTurnRecord(
                    episode_id=ep_id,
                    role=role,  # type: ignore[arg-type]
                    raw_content=text,
                    resolved_content=text,
                    timestamp_utc=ts_utc,
                    local_date=ldate,
                    time_bucket=bucket,  # type: ignore[arg-type]
                    embedding_blob=blob,
                )
            )

        now_dec5 = datetime(2026, 12, 5, 6, 30, 0, tzinfo=UTC)

        # Ring 1 expansion: Asked for "yesterday evening", found in "yesterday MORNING"
        yday_evening = resolver.resolve_expression(
            "yesterday evening", now_utc=now_dec5
        )
        bh_res = await retriever.hybrid_search(
            "black hole Hawking radiation", window=yday_evening, now_utc=now_dec5
        )
        assert bh_res.status == "FOUND_OUTSIDE_WINDOW"
        assert bh_res.matched_ring == "RING_1_SAME_DAY_AND_TODAY"
        assert bh_res.episodes[0].time_bucket == "MORNING"

        # Ring 3 archive expansion: Asked for "yesterday", found >1 year ago
        yday = resolver.resolve_expression("yesterday", now_utc=now_dec5)
        triton_res = await retriever.hybrid_search(
            "CUDA Triton kernel sparse attention", window=yday, now_utc=now_dec5
        )
        assert triton_res.status == "FOUND_OUTSIDE_WINDOW"
        assert triton_res.matched_ring == "RING_3_ARCHIVE"
        assert triton_res.episodes[0].local_date == "2025-09-26"

        # Mathematical relevance gate blocks unrelated topics even if a generic word overlaps
        unrelated_res = await retriever.hybrid_search(
            "buying a luxury yacht or sailboat", window=yday, now_utc=now_dec5
        )
        assert unrelated_res.status == "NEVER_DISCUSSED"
        assert unrelated_res.episodes == []

        # Exact SQL aggregation beyond top-k
        agg = await retriever.aggregate_mentions("gym")
        assert agg.total_matching_messages == 12
        assert agg.distinct_episodes == 12
    finally:
        await vault.close()