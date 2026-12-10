from __future__ import annotations

from pathlib import Path

import pytest

from src.core.config import MemoryConfig
from src.memory.embedder import OnixEmbedder, serialize_float32
from src.memory.vault import ConversationTurnRecord, OnixVault


@pytest.mark.asyncio
async def test_vault_atomic_insert_patch_and_rollback(
    tmp_path: Path,
    shared_emb_cache_dir: Path,
    shared_embedder: OnixEmbedder,
) -> None:
    cfg = MemoryConfig(
        db_path=tmp_path / "vault_acid.db",
        embedding_cache_dir=shared_emb_cache_dir,
    )
    vault = OnixVault(cfg)
    await vault.open()

    try:
        # 1. Atomic insert into episodes, conversations, FTS5, and sqlite-vec
        initial_text = "He helped configure Docker Compose for TerraVision."
        blob = await shared_embedder.embed_passage(initial_text)
        row_id = await vault.insert_conversation_turn(
            ConversationTurnRecord(
                episode_id="ep_001",
                role="user",
                raw_content=initial_text,
                resolved_content=initial_text,
                timestamp_utc="2026-12-05T06:00:00Z",
                local_date="2026-12-05",
                time_bucket="MORNING",
                embedding_blob=blob,
            )
        )
        assert row_id == 1

        # 2. Retroactive coreference patch updates conversations, FTS5, and vec0 atomically
        patched_text = "Aman helped configure Docker Compose for TerraVision."
        patched_blob = await shared_embedder.embed_passage(patched_text)
        await vault.patch_conversation_turn_content(
            row_id=row_id,
            new_resolved_content=patched_text,
            new_embedding_blob=patched_blob,
        )

        async with vault.read_connection() as rconn:
            cur = await rconn.execute("PRAGMA journal_mode;")
            assert (await cur.fetchone())[0].lower() == "wal"

            cur = await rconn.execute(
                "SELECT rowid FROM conversations_fts WHERE conversations_fts MATCH ?;",
                ('"Aman"',),
            )
            fts_rows = await cur.fetchall()
            assert len(fts_rows) == 1
            assert fts_rows[0]["rowid"] == row_id

            q_blob = await shared_embedder.embed_query("Who helped with Docker?")
            cur = await rconn.execute(
                "SELECT rowid, distance FROM conversations_vec WHERE embedding MATCH ? AND k = 1;",
                (q_blob,),
            )
            vec_rows = await cur.fetchall()
            assert len(vec_rows) == 1
            assert vec_rows[0]["rowid"] == row_id
            assert 0.0 <= vec_rows[0]["distance"] < 0.6

        # 3. Rollback on corrupted embedding prevents orphan rows across all 4 tables
        bad_blob = serialize_float32([0.1, 0.2, 0.3])
        with pytest.raises(Exception):
            await vault.insert_conversation_turn(
                ConversationTurnRecord(
                    episode_id="ep_orphan_check",
                    role="user",
                    raw_content="corrupt turn",
                    resolved_content="corrupt turn",
                    timestamp_utc="2026-12-05T06:05:00Z",
                    local_date="2026-12-05",
                    time_bucket="MORNING",
                    embedding_blob=bad_blob,
                )
            )

        async with vault.read_connection() as rconn:
            cur = await rconn.execute(
                "SELECT COUNT(*) FROM episodes WHERE episode_id = 'ep_orphan_check';"
            )
            assert (await cur.fetchone())[0] == 0

            for table in ("conversations", "conversations_fts", "conversations_vec"):
                cur = await rconn.execute(f"SELECT COUNT(*) FROM {table};")
                assert (await cur.fetchone())[0] == 1
    finally:
        await vault.close()


@pytest.mark.asyncio
async def test_bitemporal_memory_nodes_and_trisignal_retrieval(
    tmp_path: Path,
    shared_emb_cache_dir: Path,
    shared_embedder: OnixEmbedder,
) -> None:
    cfg = MemoryConfig(
        db_path=tmp_path / "memory_nodes_vault.db",
        embedding_cache_dir=shared_emb_cache_dir,
    )
    vault = OnixVault(cfg)
    await vault.open()

    try:
        # Node A: Scheduled for 2026-12-08 (zero lexical overlap with "staying home all day")
        stmt_park = "User plans to go to the park with friends."
        node_park = await vault.insert_memory_node(
            statement=stmt_park,
            node_type="PLAN",
            target_date="2026-12-08",
            created_at_utc="2026-12-08T03:00:00Z",
            embedding_blob=await shared_embedder.embed_passage(stmt_park),
        )

        # Node B: Unscheduled active plan ("Doomsday movie")
        stmt_movie = "User plans to watch Doomsday movie with friends."
        node_movie = await vault.insert_memory_node(
            statement=stmt_movie,
            node_type="PLAN",
            target_date=None,
            created_at_utc="2026-12-08T04:00:00Z",
            embedding_blob=await shared_embedder.embed_passage(stmt_movie),
        )

        # Node C: Already CANCELLED node (must NEVER appear in candidate retrieval)
        stmt_old = "User planned a beach trip."
        node_old = await vault.insert_memory_node(
            statement=stmt_old,
            node_type="PLAN",
            target_date="2026-12-08",
            created_at_utc="2026-12-07T10:00:00Z",
            embedding_blob=await shared_embedder.embed_passage(stmt_old),
        )
        closed = await vault.transition_memory_node_status(
            node_id=node_old,
            new_status="CANCELLED",
            updated_at_utc="2026-12-07T12:00:00Z",
        )
        assert closed is True
        # Double-closing an already-closed node is a safe no-op
        assert (
            await vault.transition_memory_node_status(
                node_id=node_old,
                new_status="COMPLETED",
                updated_at_utc="2026-12-07T13:00:00Z",
            )
            is False
        )

        # Query with zero shared keywords ("The plan is cancelled.") still surfaces:
        # - node_park via Signal 2 (date_anchor:2026-12-08)
        # - node_movie via Signal 3 (recent_active_commitment)
        # - and excludes node_old (CANCELLED)
        q_blob = await shared_embedder.embed_query("The plan is cancelled.")
        candidates = await vault.retrieve_candidate_memory_nodes(
            query_blob=q_blob,
            target_local_date="2026-12-08",
        )
        by_id = {c.node_id: c for c in candidates}

        assert node_old not in by_id
        assert node_park in by_id
        assert "date_anchor:2026-12-08" in by_id[node_park].match_signals
        assert node_movie in by_id
        assert "recent_active_commitment" in by_id[node_movie].match_signals

        # Supersede node_movie with a replacement node
        stmt_series = "User plans to watch Stranger Things instead."
        node_series = await vault.insert_memory_node(
            statement=stmt_series,
            node_type="PLAN",
            target_date=None,
            created_at_utc="2026-12-08T05:00:00Z",
            embedding_blob=await shared_embedder.embed_passage(stmt_series),
        )
        assert (
            await vault.transition_memory_node_status(
                node_id=node_movie,
                new_status="SUPERSEDED",
                updated_at_utc="2026-12-08T05:00:00Z",
                superseded_by_node_id=node_series,
            )
            is True
        )

        async with vault.read_connection() as rconn:
            cur = await rconn.execute(
                "SELECT status, updated_at_utc, superseded_by_node_id FROM memory_nodes WHERE node_id = ?;",
                (node_movie,),
            )
            row = await cur.fetchone()
            assert row["status"] == "SUPERSEDED"
            assert row["updated_at_utc"] == "2026-12-08T05:00:00Z"
            assert row["superseded_by_node_id"] == node_series
    finally:
        await vault.close()