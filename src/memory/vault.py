from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

import aiosqlite
import sqlite_vec

from src.core.config import MemoryConfig
from src.memory.migrations import apply_migrations

TimeBucket = Literal["LATE_NIGHT", "MORNING", "AFTERNOON", "EVENING"]
RoleType = Literal["user", "assistant", "tool"]
MemoryNodeType = Literal["PLAN", "COMMITMENT", "EXCLUSIVE_STANCE", "PREFERENCE", "FACT"]
MemoryNodeStatus = Literal["ACTIVE", "SUPERSEDED", "CANCELLED", "COMPLETED"]


@dataclass(frozen=True, slots=True)
class ConversationTurnRecord:
    episode_id: str
    role: RoleType
    raw_content: str
    resolved_content: str
    timestamp_utc: str
    local_date: str
    time_bucket: TimeBucket
    embedding_blob: bytes
    is_proactive: bool = False


@dataclass(frozen=True, slots=True)
class CandidateMemoryNode:
    node_id: str
    statement: str
    node_type: MemoryNodeType
    status: MemoryNodeStatus
    target_date: str | None
    created_at_utc: str
    match_signals: tuple[str, ...]


class OnixVault:
    """ACID SQLite + FTS5 + sqlite-vec storage engine with WAL concurrency."""

    def __init__(self, config: MemoryConfig) -> None:
        self._cfg = config
        self._write_conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    async def open(self) -> None:
        self._cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_conn = await self._connect_configured()
        await apply_migrations(self._write_conn, self._cfg.embedding_dim)

    async def close(self) -> None:
        if self._write_conn is not None:
            await self._write_conn.close()
            self._write_conn = None

    async def _connect_configured(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(
            str(self._cfg.db_path),
            isolation_level=None,
        )
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA synchronous = NORMAL;")
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.execute(f"PRAGMA busy_timeout = {self._cfg.busy_timeout_ms};")

        await conn.enable_load_extension(True)
        await conn.load_extension(sqlite_vec.loadable_path())
        await conn.enable_load_extension(False)
        return conn

    @asynccontextmanager
    async def read_connection(self) -> AsyncIterator[aiosqlite.Connection]:
        """Opens a non-blocking WAL snapshot reader connection."""
        conn = await self._connect_configured()
        try:
            yield conn
        finally:
            await conn.close()

    @asynccontextmanager
    async def write_transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Serializes writers and guarantees atomic BEGIN IMMEDIATE / ROLLBACK."""
        if self._write_conn is None:
            raise RuntimeError("OnixVault is not open. Call await vault.open() first.")
        async with self._write_lock:
            await self._write_conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._write_conn
                await self._write_conn.execute("COMMIT;")
            except Exception:
                await self._write_conn.execute("ROLLBACK;")
                raise

    async def upsert_episode(
        self,
        conn: aiosqlite.Connection,
        *,
        episode_id: str,
        started_at_utc: str,
        ended_at_utc: str,
        local_date: str,
        time_bucket: TimeBucket,
        topic_summary: str | None = None,
    ) -> None:
        await conn.execute(
            """
            INSERT INTO episodes (
                episode_id, started_at_utc, ended_at_utc, local_date, time_bucket, topic_summary, turn_count
            )
            VALUES (?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(episode_id) DO UPDATE SET
                ended_at_utc = excluded.ended_at_utc,
                turn_count = episodes.turn_count + 1,
                topic_summary = COALESCE(excluded.topic_summary, episodes.topic_summary);
            """,
            (
                episode_id,
                started_at_utc,
                ended_at_utc,
                local_date,
                time_bucket,
                topic_summary,
            ),
        )

    async def insert_conversation_turn(self, turn: ConversationTurnRecord) -> int:
        """Atomically writes conversation row, FTS5 entry, and vec0 embedding in one transaction."""
        async with self.write_transaction() as conn:
            await self.upsert_episode(
                conn,
                episode_id=turn.episode_id,
                started_at_utc=turn.timestamp_utc,
                ended_at_utc=turn.timestamp_utc,
                local_date=turn.local_date,
                time_bucket=turn.time_bucket,
            )

            cursor = await conn.execute(
                """
                INSERT INTO conversations (
                    episode_id, role, raw_content, resolved_content,
                    timestamp_utc, local_date, time_bucket, is_proactive
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    turn.episode_id,
                    turn.role,
                    turn.raw_content,
                    turn.resolved_content,
                    turn.timestamp_utc,
                    turn.local_date,
                    turn.time_bucket,
                    1 if turn.is_proactive else 0,
                ),
            )
            row_id = cursor.lastrowid
            if row_id is None:
                raise RuntimeError(
                    "Failed to retrieve lastrowid for inserted conversation turn."
                )

            await conn.execute(
                "INSERT INTO conversations_fts (rowid, resolved_content) VALUES (?, ?);",
                (row_id, turn.resolved_content),
            )
            await conn.execute(
                "INSERT INTO conversations_vec (rowid, embedding) VALUES (?, ?);",
                (row_id, turn.embedding_blob),
            )
            return int(row_id)

    async def patch_conversation_turn_content(
        self,
        *,
        row_id: int,
        new_resolved_content: str,
        new_embedding_blob: bytes,
    ) -> None:
        """Atomically updates resolved_content, FTS5 index, and vec0 embedding for an existing turn."""
        async with self.write_transaction() as conn:
            await conn.execute(
                "UPDATE conversations SET resolved_content = ? WHERE id = ?;",
                (new_resolved_content, row_id),
            )
            await conn.execute(
                "DELETE FROM conversations_fts WHERE rowid = ?;",
                (row_id,),
            )
            await conn.execute(
                "INSERT INTO conversations_fts (rowid, resolved_content) VALUES (?, ?);",
                (row_id, new_resolved_content),
            )
            await conn.execute(
                "DELETE FROM conversations_vec WHERE rowid = ?;",
                (row_id,),
            )
            await conn.execute(
                "INSERT INTO conversations_vec (rowid, embedding) VALUES (?, ?);",
                (row_id, new_embedding_blob),
            )

    async def insert_memory_node(
        self,
        *,
        statement: str,
        node_type: MemoryNodeType,
        target_date: str | None,
        created_at_utc: str,
        embedding_blob: bytes,
        source_episode_id: str | None = None,
    ) -> str:
        """Atomically stores a bi-temporal memory node and its vector embedding."""
        node_id = f"node_{uuid.uuid4().hex[:12]}"
        async with self.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO memory_nodes (
                    node_id, statement, node_type, status, target_date,
                    created_at_utc, updated_at_utc, source_episode_id
                )
                VALUES (?, ?, ?, 'ACTIVE', ?, ?, ?, ?);
                """,
                (
                    node_id,
                    statement.strip(),
                    node_type,
                    target_date,
                    created_at_utc,
                    created_at_utc,
                    source_episode_id,
                ),
            )
            cur = await conn.execute(
                "SELECT rowid FROM memory_nodes WHERE node_id = ?;",
                (node_id,),
            )
            row = await cur.fetchone()
            if row is None:
                raise RuntimeError(f"Failed to resolve rowid for memory_node {node_id}")
            await conn.execute(
                "INSERT INTO memory_nodes_vec (rowid, embedding) VALUES (?, ?);",
                (int(row["rowid"]), embedding_blob),
            )
        return node_id

    async def transition_memory_node_status(
        self,
        *,
        node_id: str,
        new_status: MemoryNodeStatus,
        updated_at_utc: str,
        superseded_by_node_id: str | None = None,
    ) -> bool:
        """Transitions an ACTIVE memory node to CANCELLED, SUPERSEDED, or COMPLETED."""
        async with self.write_transaction() as conn:
            cur = await conn.execute(
                """
                UPDATE memory_nodes
                SET status = ?, updated_at_utc = ?, superseded_by_node_id = ?
                WHERE node_id = ? AND status = 'ACTIVE';
                """,
                (new_status, updated_at_utc, superseded_by_node_id, node_id),
            )
            return cur.rowcount > 0

    async def retrieve_candidate_memory_nodes(
        self,
        *,
        query_blob: bytes,
        target_local_date: str,
        mentioned_target_date: str | None = None,
        vector_limit: int = 4,
        recent_limit: int = 3,
        min_cosine: float = 0.42,
    ) -> list[CandidateMemoryNode]:
        """
        Tri-Signal Candidate Retrieval over ACTIVE bi-temporal memory nodes:
        1. Semantic Vector Similarity (catches topic-linked reversals across days).
        2. Chronological Target-Date Anchor (catches scheduled plans on their target day with zero shared words).
        3. Most Recent Active Commitments/Plans (catches zero-overlap coreferences like 'the plan is cancelled').
        """
        merged: dict[str, dict[str, Any]] = {}

        def _register(row: aiosqlite.Row, signal: str) -> None:
            nid = str(row["node_id"])
            if nid not in merged:
                merged[nid] = {
                    "node_id": nid,
                    "statement": str(row["statement"]),
                    "node_type": str(row["node_type"]),
                    "status": str(row["status"]),
                    "target_date": (
                        str(row["target_date"]) if row["target_date"] else None
                    ),
                    "created_at_utc": str(row["created_at_utc"]),
                    "signals": [signal],
                }
            elif signal not in merged[nid]["signals"]:
                merged[nid]["signals"].append(signal)

        async with self.read_connection() as conn:
            # Signal 1: Dense Vector Similarity over ACTIVE memory nodes
            vec_cur = await conn.execute(
                """
                SELECT
                    m.node_id, m.statement, m.node_type, m.status, m.target_date, m.created_at_utc,
                    v.distance AS distance
                FROM memory_nodes_vec v
                JOIN memory_nodes m ON m.rowid = v.rowid
                WHERE v.embedding MATCH ? AND k = ? AND m.status = 'ACTIVE'
                ORDER BY v.distance ASC
                LIMIT ?;
                """,
                (query_blob, vector_limit * 4, vector_limit),
            )
            for row in await vec_cur.fetchall():
                cosine_sim = max(0.0, min(1.0, 1.0 - float(row["distance"])))
                if cosine_sim >= min_cosine:
                    _register(row, f"vector_sim:{cosine_sim:.2f}")

            # Signal 2: Date-Anchor Lookup (today + any explicit date mentioned in the turn)
            date_targets = {target_local_date}
            if mentioned_target_date:
                date_targets.add(mentioned_target_date)
            placeholders = ",".join("?" for _ in date_targets)
            date_cur = await conn.execute(
                f"""
                SELECT node_id, statement, node_type, status, target_date, created_at_utc
                FROM memory_nodes
                WHERE status = 'ACTIVE' AND target_date IN ({placeholders})
                ORDER BY created_at_utc ASC;
                """,
                list(date_targets),
            )
            for row in await date_cur.fetchall():
                _register(row, f"date_anchor:{row['target_date']}")

            # Signal 3: Most Recent Active Plans / Commitments / Exclusive Stances
            recent_cur = await conn.execute(
                """
                SELECT node_id, statement, node_type, status, target_date, created_at_utc
                FROM memory_nodes
                WHERE status = 'ACTIVE'
                  AND node_type IN ('PLAN', 'COMMITMENT', 'EXCLUSIVE_STANCE')
                ORDER BY created_at_utc DESC
                LIMIT ?;
                """,
                (recent_limit,),
            )
            for row in await recent_cur.fetchall():
                _register(row, "recent_active_commitment")

        return [
            CandidateMemoryNode(
                node_id=item["node_id"],
                statement=item["statement"],
                node_type=item["node_type"],
                status=item["status"],
                target_date=item["target_date"],
                created_at_utc=item["created_at_utc"],
                match_signals=tuple(item["signals"]),
            )
            for item in merged.values()
        ]