from __future__ import annotations

from typing import Final

import aiosqlite

CURRENT_SCHEMA_VERSION: Final[int] = 3


def build_v1_ddl(embedding_dim: int) -> str:
    return f"""
    -- 1. Conversational Episodes (30-min session clustering)
    CREATE TABLE IF NOT EXISTS episodes (
        episode_id TEXT PRIMARY KEY,
        started_at_utc TEXT NOT NULL,
        ended_at_utc TEXT NOT NULL,
        local_date TEXT NOT NULL,
        time_bucket TEXT NOT NULL CHECK (time_bucket IN ('LATE_NIGHT', 'MORNING', 'AFTERNOON', 'EVENING')),
        topic_summary TEXT,
        turn_count INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_episodes_started ON episodes(started_at_utc);
    CREATE INDEX IF NOT EXISTS idx_episodes_local_date ON episodes(local_date);

    -- 2. Conversations (Raw + Coreference-Resolved Content)
    CREATE TABLE IF NOT EXISTS conversations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        episode_id TEXT NOT NULL REFERENCES episodes(episode_id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
        raw_content TEXT NOT NULL,
        resolved_content TEXT NOT NULL,
        timestamp_utc TEXT NOT NULL,
        local_date TEXT NOT NULL,
        time_bucket TEXT NOT NULL CHECK (time_bucket IN ('LATE_NIGHT', 'MORNING', 'AFTERNOON', 'EVENING'))
    );
    CREATE INDEX IF NOT EXISTS idx_conv_episode ON conversations(episode_id);
    CREATE INDEX IF NOT EXISTS idx_conv_timestamp ON conversations(timestamp_utc);
    CREATE INDEX IF NOT EXISTS idx_conv_local_date ON conversations(local_date);

    -- 2a. Sparse BM25 Full-Text Index (external content synced via explicit ACID writes)
    CREATE VIRTUAL TABLE IF NOT EXISTS conversations_fts USING fts5(
        resolved_content,
        tokenize='porter unicode61'
    );

    -- 2b. Dense Vector Index (sqlite-vec cosine distance)
    CREATE VIRTUAL TABLE IF NOT EXISTS conversations_vec USING vec0(
        embedding float[{embedding_dim}] distance_metric=cosine
    );

    -- 3. Open Loops (Unfinished Commitments, Deadlines, Scheduled Reminders)
    CREATE TABLE IF NOT EXISTS open_loops (
        id TEXT PRIMARY KEY,
        description TEXT NOT NULL,
        loop_type TEXT NOT NULL CHECK (loop_type IN ('COMMITMENT', 'REMINDER', 'DEADLINE')),
        status TEXT NOT NULL CHECK (status IN ('OPEN', 'SNOOZED', 'COMPLETED', 'EXPIRED', 'DISMISSED')),
        due_at_utc TEXT,
        priority INTEGER NOT NULL DEFAULT 2 CHECK (priority BETWEEN 1 AND 3),
        source_episode_id TEXT REFERENCES episodes(episode_id) ON DELETE SET NULL,
        created_at_utc TEXT NOT NULL,
        resolved_at_utc TEXT,
        alerted_count INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_loops_status_due ON open_loops(status, due_at_utc);

    -- 4. Entities (Social & Project Graph)
    CREATE TABLE IF NOT EXISTS entities (
        entity_id TEXT PRIMARY KEY,
        canonical_name TEXT NOT NULL,
        aliases_json TEXT NOT NULL DEFAULT '[]',
        entity_type TEXT NOT NULL CHECK (entity_type IN ('PERSON', 'PROJECT', 'PLACE', 'ORG', 'SYSTEM')),
        last_mentioned_at_utc TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(canonical_name COLLATE NOCASE);

    -- 4a. Bi-Temporal Entity Attributes
    CREATE TABLE IF NOT EXISTS entity_attributes (
        attr_id TEXT PRIMARY KEY,
        entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
        attribute_key TEXT NOT NULL,
        attribute_value TEXT NOT NULL,
        event_date TEXT,
        status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'SUPERSEDED', 'RETRACTED', 'PENDING_GUARD')),
        guard_reason TEXT,
        guard_expires_at_utc TEXT,
        valid_from_utc TEXT NOT NULL,
        valid_to_utc TEXT,
        source_episode_id TEXT REFERENCES episodes(episode_id) ON DELETE SET NULL
    );
    CREATE INDEX IF NOT EXISTS idx_entity_attrs_lookup ON entity_attributes(entity_id, attribute_key, status);
    CREATE INDEX IF NOT EXISTS idx_entity_attrs_event_date ON entity_attributes(event_date, status);

    -- 5. Task Stack (LIFO Interruption State Machine)
    CREATE TABLE IF NOT EXISTS task_stack (
        task_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        step_context TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'PAUSED', 'COMPLETED', 'ARCHIVED', 'ABANDONED')),
        stack_depth INTEGER NOT NULL DEFAULT 0,
        created_at_utc TEXT NOT NULL,
        paused_at_utc TEXT,
        expires_at_utc TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_task_stack_status ON task_stack(status, stack_depth DESC);

    -- 6. Creator Profile (Bi-Temporal Preferences, Convictions, Schedule Rules, Goals)
    CREATE TABLE IF NOT EXISTS creator_profile (
        fact_id TEXT PRIMARY KEY,
        category TEXT NOT NULL CHECK (category IN ('PREFERENCE', 'CONVICTION', 'SCHEDULE_RULE', 'IDENTITY', 'GOAL')),
        fact_key TEXT NOT NULL,
        fact_value TEXT NOT NULL,
        confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
        status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'SUPERSEDED', 'RETRACTED', 'PENDING_GUARD')),
        guard_reason TEXT,
        guard_expires_at_utc TEXT,
        valid_from_utc TEXT NOT NULL,
        valid_to_utc TEXT,
        source_episode_id TEXT REFERENCES episodes(episode_id) ON DELETE SET NULL
    );
    CREATE INDEX IF NOT EXISTS idx_profile_key_status ON creator_profile(fact_key, status);
    """


def build_v2_ddl() -> str:
    return """
    -- 7. Persistent Clarification State Machine
    CREATE TABLE IF NOT EXISTS pending_clarifications (
        clarification_id TEXT PRIMARY KEY,
        topic_key TEXT NOT NULL,
        question_text TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('OPEN', 'RESOLVED', 'DISMISSED')),
        created_at_utc TEXT NOT NULL,
        resolved_at_utc TEXT
    );
    CREATE UNIQUE INDEX IF NOT EXISTS idx_open_clarification_topic
        ON pending_clarifications(topic_key)
        WHERE status = 'OPEN';
    """


def build_v3_ddl(embedding_dim: int) -> str:
    return f"""
    -- 8. Proactive Turn Flag (Prevents Cold Path Self-Loop Conflicts)
    ALTER TABLE conversations ADD COLUMN is_proactive INTEGER NOT NULL DEFAULT 0;

    -- 9. Bi-Temporal Memory Nodes (Plans, Commitments, Exclusive Stances, Preferences & Facts)
    CREATE TABLE IF NOT EXISTS memory_nodes (
        node_id TEXT PRIMARY KEY,
        statement TEXT NOT NULL,
        node_type TEXT NOT NULL CHECK (node_type IN ('PLAN', 'COMMITMENT', 'EXCLUSIVE_STANCE', 'PREFERENCE', 'FACT')),
        status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'SUPERSEDED', 'CANCELLED', 'COMPLETED')),
        target_date TEXT,
        created_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL,
        superseded_by_node_id TEXT,
        source_episode_id TEXT REFERENCES episodes(episode_id) ON DELETE SET NULL
    );
    CREATE INDEX IF NOT EXISTS idx_memory_nodes_status_date ON memory_nodes(status, target_date);
    CREATE INDEX IF NOT EXISTS idx_memory_nodes_created ON memory_nodes(status, created_at_utc DESC);

    -- 9a. Dense Vector Index for Active Memory Node Tri-Signal Retrieval
    CREATE VIRTUAL TABLE IF NOT EXISTS memory_nodes_vec USING vec0(
        embedding float[{embedding_dim}] distance_metric=cosine
    );
    """


async def apply_migrations(conn: aiosqlite.Connection, embedding_dim: int) -> None:
    cursor = await conn.execute("PRAGMA user_version;")
    row = await cursor.fetchone()
    current_version = int(row[0]) if row else 0

    if current_version >= CURRENT_SCHEMA_VERSION:
        return

    await conn.execute("BEGIN IMMEDIATE;")
    try:
        if current_version < 1:
            await conn.executescript(build_v1_ddl(embedding_dim))
        if current_version < 2:
            await conn.executescript(build_v2_ddl())
        if current_version < 3:
            await conn.executescript(build_v3_ddl(embedding_dim))
        await conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION};")
        await conn.commit()
    except Exception:
        await conn.rollback()
        raise