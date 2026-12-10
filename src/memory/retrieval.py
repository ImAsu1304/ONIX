from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from src.core.config import MemoryConfig, RetrievalConfig
from src.memory.embedder import OnixEmbedder
from src.memory.temporal import TemporalWindow, parse_utc_iso, to_utc_iso
from src.memory.vault import OnixVault

SearchStatus = Literal["FOUND", "FOUND_OUTSIDE_WINDOW", "NEVER_DISCUSSED"]
ExpansionRing = Literal[
    "RING_0_EXACT", "RING_1_SAME_DAY_AND_TODAY", "RING_2_RECENT", "RING_3_ARCHIVE"
]
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

# Universal grammatical function words only — never domain or temporal words
_GRAMMATICAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "nor",
        "so",
        "yet",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "into",
        "about",
        "i",
        "me",
        "my",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "it",
        "its",
        "they",
        "them",
        "their",
        "what",
        "when",
        "where",
        "who",
        "whom",
        "which",
        "why",
        "how",
        "that",
        "this",
        "these",
        "those",
        "there",
        "here",
    }
)


def extract_query_terms(raw_query: str) -> list[str]:
    """Extracts deduplicated content tokens excluding grammatical function words."""
    raw_tokens = [tok for tok in _FTS_TOKEN_RE.findall(raw_query) if len(tok) >= 2]
    if not raw_tokens:
        return []
    filtered = [tok for tok in raw_tokens if tok.lower() not in _GRAMMATICAL_STOPWORDS]
    tokens = filtered if filtered else raw_tokens
    seen: set[str] = set()
    unique: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            unique.append(tok)
    return unique


def sanitize_fts5_query(raw_query: str) -> str:
    """Converts free-form text into a safe FTS5 OR query without syntax errors."""
    terms = extract_query_terms(raw_query)
    if not terms:
        return ""
    return " OR ".join(f'"{tok}"' for tok in terms)


@dataclass(frozen=True, slots=True)
class RetrievedTurn:
    row_id: int
    episode_id: str
    role: str
    content: str
    timestamp_utc: str
    local_date: str
    time_bucket: str
    rrf_score: float
    cosine_similarity: float | None
    bm25_rank: int | None
    vec_rank: int | None


@dataclass(frozen=True, slots=True)
class EpisodeCluster:
    episode_id: str
    local_date: str
    time_bucket: str
    started_at_utc: str
    ended_at_utc: str
    topic_summary: str | None
    top_rrf_score: float
    max_cosine_similarity: float | None
    turns: list[RetrievedTurn] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class HybridSearchResult:
    status: SearchStatus
    matched_ring: ExpansionRing | None
    query: str
    requested_window: TemporalWindow | None
    actual_window: TemporalWindow | None
    episodes: list[EpisodeCluster]


@dataclass(frozen=True, slots=True)
class AggregationResult:
    term: str
    total_matching_messages: int
    distinct_episodes: int
    by_local_date: list[tuple[str, int]]


class OnixRetriever:
    """Production hybrid RRF, 4-ring progressive expansion, chronological, and aggregate retriever."""

    def __init__(
        self,
        vault: OnixVault,
        embedder: OnixEmbedder,
        retrieval_cfg: RetrievalConfig,
        memory_cfg: MemoryConfig,
    ) -> None:
        self._vault = vault
        self._embedder = embedder
        self._cfg = retrieval_cfg
        self._tz = ZoneInfo(memory_cfg.timezone)

    async def hybrid_search(
        self,
        query: str,
        *,
        window: TemporalWindow | None = None,
        top_k_episodes: int | None = None,
        allow_temporal_expansion: bool = True,
        now_utc: datetime | None = None,
    ) -> HybridSearchResult:
        """
        Executes hybrid RRF search with 4-Ring Progressive Temporal Expansion:
        - Ring 0: Exact requested window (cosine floor = min_cosine_similarity)
        - Ring 1: Full requested calendar day + today up to now (same floor)
        - Ring 2: Rolling [requested_start - ring2_recent_days, now] (ring2 floor)
        - Ring 3: Unbounded all-time archive (strict ring3_archive floor)
        """
        clean_query = query.strip()
        if not clean_query:
            return HybridSearchResult(
                status="NEVER_DISCUSSED",
                matched_ring=None,
                query=query,
                requested_window=window,
                actual_window=None,
                episodes=[],
            )

        query_blob = await self._embedder.embed_query(clean_query)
        query_terms = extract_query_terms(clean_query)
        fts_expr = " OR ".join(f'"{t}"' for t in query_terms) if query_terms else ""
        max_eps = top_k_episodes or self._cfg.top_k_episodes
        ref_utc = (now_utc or datetime.now(UTC)).astimezone(UTC)

        if window is None:
            clusters = await self._execute_ring_query(
                query=clean_query,
                query_blob=query_blob,
                query_terms=query_terms,
                fts_expr=fts_expr,
                window=None,
                min_cosine=self._cfg.min_cosine_similarity,
                max_episodes=max_eps,
                ref_utc=ref_utc,
            )
            if clusters:
                return HybridSearchResult(
                    status="FOUND",
                    matched_ring="RING_0_EXACT",
                    query=clean_query,
                    requested_window=None,
                    actual_window=None,
                    episodes=clusters,
                )
            return HybridSearchResult(
                status="NEVER_DISCUSSED",
                matched_ring=None,
                query=clean_query,
                requested_window=None,
                actual_window=None,
                episodes=[],
            )

        rings = self._build_expansion_rings(window, ref_utc, allow_temporal_expansion)

        for ring_name, ring_window, min_cos in rings:
            clusters = await self._execute_ring_query(
                query=clean_query,
                query_blob=query_blob,
                query_terms=query_terms,
                fts_expr=fts_expr,
                window=ring_window,
                min_cosine=min_cos,
                max_episodes=max_eps,
                ref_utc=ref_utc,
            )
            if clusters:
                status: SearchStatus = (
                    "FOUND" if ring_name == "RING_0_EXACT" else "FOUND_OUTSIDE_WINDOW"
                )
                return HybridSearchResult(
                    status=status,
                    matched_ring=ring_name,
                    query=clean_query,
                    requested_window=window,
                    actual_window=ring_window,
                    episodes=clusters,
                )

        return HybridSearchResult(
            status="NEVER_DISCUSSED",
            matched_ring=None,
            query=clean_query,
            requested_window=window,
            actual_window=None,
            episodes=[],
        )

    def _build_expansion_rings(
        self,
        requested: TemporalWindow,
        ref_utc: datetime,
        allow_expansion: bool,
    ) -> list[tuple[ExpansionRing, TemporalWindow | None, float]]:
        rings: list[tuple[ExpansionRing, TemporalWindow | None, float]] = [
            ("RING_0_EXACT", requested, self._cfg.min_cosine_similarity),
        ]
        if not allow_expansion:
            return rings

        req_start_dt = parse_utc_iso(requested.start_utc)
        req_local_date = req_start_dt.astimezone(self._tz).date()
        ring1_start_utc = to_utc_iso(
            datetime.combine(req_local_date, time.min, tzinfo=self._tz).astimezone(UTC)
        )
        ring1_end_utc = to_utc_iso(ref_utc)

        ring1_window = TemporalWindow(
            start_utc=ring1_start_utc,
            end_utc=ring1_end_utc,
            label="same_day_through_today",
            time_bucket=None,
        )
        if ring1_window != requested:
            rings.append(
                (
                    "RING_1_SAME_DAY_AND_TODAY",
                    ring1_window,
                    self._cfg.min_cosine_similarity,
                )
            )

        ring2_start_dt = req_start_dt - timedelta(days=self._cfg.ring2_recent_days)
        ring2_window = TemporalWindow(
            start_utc=to_utc_iso(ring2_start_dt),
            end_utc=ring1_end_utc,
            label=f"recent_{self._cfg.ring2_recent_days}d",
            time_bucket=None,
        )
        rings.append(
            ("RING_2_RECENT", ring2_window, self._cfg.ring2_min_cosine_similarity)
        )

        rings.append(
            ("RING_3_ARCHIVE", None, self._cfg.ring3_archive_min_cosine_similarity)
        )
        return rings

    async def _execute_ring_query(
        self,
        *,
        query: str,
        query_blob: bytes,
        query_terms: list[str],
        fts_expr: str,
        window: TemporalWindow | None,
        min_cosine: float,
        max_episodes: int,
        ref_utc: datetime,
    ) -> list[EpisodeCluster]:
        limit = self._cfg.candidate_limit
        k_rrf = self._cfg.rrf_k

        time_clauses: list[str] = []
        time_params: list[object] = []
        if window is not None:
            time_clauses.append("c.timestamp_utc BETWEEN ? AND ?")
            time_params.extend([window.start_utc, window.end_utc])
            if window.time_bucket is not None:
                time_clauses.append("c.time_bucket = ?")
                time_params.append(window.time_bucket)

        where_sql = f"AND {' AND '.join(time_clauses)}" if time_clauses else ""

        async with self._vault.read_connection() as conn:
            vec_k = limit * 6 if time_clauses else limit
            vec_sql = f"""
                SELECT
                    v.rowid AS row_id,
                    v.distance AS distance,
                    c.episode_id,
                    c.role,
                    c.resolved_content,
                    c.timestamp_utc,
                    c.local_date,
                    c.time_bucket
                FROM conversations_vec v
                JOIN conversations c ON c.id = v.rowid
                WHERE v.embedding MATCH ? AND k = ?
                {where_sql}
                ORDER BY v.distance ASC
                LIMIT ?;
            """
            vec_cur = await conn.execute(
                vec_sql, [query_blob, vec_k, *time_params, limit]
            )
            vec_rows = await vec_cur.fetchall()

            fts_rows = []
            if fts_expr:
                fts_sql = f"""
                    SELECT
                        f.rowid AS row_id,
                        bm25(conversations_fts) AS bm25_score,
                        c.episode_id,
                        c.role,
                        c.resolved_content,
                        c.timestamp_utc,
                        c.local_date,
                        c.time_bucket
                    FROM conversations_fts f
                    JOIN conversations c ON c.id = f.rowid
                    WHERE conversations_fts MATCH ?
                    {where_sql}
                    ORDER BY bm25_score ASC
                    LIMIT ?;
                """
                fts_cur = await conn.execute(fts_sql, [fts_expr, *time_params, limit])
                fts_rows = await fts_cur.fetchall()

        if not vec_rows and not fts_rows:
            return []

        vec_rank_map: dict[int, tuple[int, float]] = {}
        row_meta: dict[int, dict[str, str]] = {}

        for rank_idx, r in enumerate(vec_rows, start=1):
            rid = int(r["row_id"])
            cosine_sim = max(0.0, min(1.0, 1.0 - float(r["distance"])))
            vec_rank_map[rid] = (rank_idx, cosine_sim)
            row_meta[rid] = {
                "episode_id": str(r["episode_id"]),
                "role": str(r["role"]),
                "content": str(r["resolved_content"]),
                "timestamp_utc": str(r["timestamp_utc"]),
                "local_date": str(r["local_date"]),
                "time_bucket": str(r["time_bucket"]),
            }

        fts_rank_map: dict[int, int] = {}
        for rank_idx, r in enumerate(fts_rows, start=1):
            rid = int(r["row_id"])
            fts_rank_map[rid] = rank_idx
            if rid not in row_meta:
                row_meta[rid] = {
                    "episode_id": str(r["episode_id"]),
                    "role": str(r["role"]),
                    "content": str(r["resolved_content"]),
                    "timestamp_utc": str(r["timestamp_utc"]),
                    "local_date": str(r["local_date"]),
                    "time_bucket": str(r["time_bucket"]),
                }

        scored_turns: list[RetrievedTurn] = []
        best_cosine = 0.0
        best_term_coverage = 0.0
        has_exact_fts_hit = len(fts_rank_map) > 0
        decay_lambda = math.log(2.0) / self._cfg.recency_half_life_days
        lower_terms = [t.lower() for t in query_terms]

        for rid, meta in row_meta.items():
            rrf = 0.0
            cos_sim: float | None = None
            v_rank: int | None = None
            b_rank: int | None = None

            if rid in vec_rank_map:
                v_rank, cos_sim = vec_rank_map[rid]
                rrf += 1.0 / (k_rrf + v_rank)
                if cos_sim > best_cosine:
                    best_cosine = cos_sim

            if rid in fts_rank_map:
                b_rank = fts_rank_map[rid]
                rrf += 1.0 / (k_rrf + b_rank)
                if lower_terms:
                    content_tokens = {
                        tok.lower() for tok in _FTS_TOKEN_RE.findall(meta["content"])
                    }
                    matched_count = sum(1 for t in lower_terms if t in content_tokens)
                    coverage = matched_count / len(lower_terms)
                    if coverage > best_term_coverage:
                        best_term_coverage = coverage

            age_days = max(
                0.0,
                (ref_utc - parse_utc_iso(meta["timestamp_utc"])).total_seconds()
                / 86400.0,
            )
            rrf += self._cfg.recency_weight * math.exp(-decay_lambda * age_days)

            scored_turns.append(
                RetrievedTurn(
                    row_id=rid,
                    episode_id=meta["episode_id"],
                    role=meta["role"],
                    content=meta["content"],
                    timestamp_utc=meta["timestamp_utc"],
                    local_date=meta["local_date"],
                    time_bucket=meta["time_bucket"],
                    rrf_score=rrf,
                    cosine_similarity=cos_sim,
                    bm25_rank=b_rank,
                    vec_rank=v_rank,
                )
            )

        # Mathematical relevance gate: prevent single accidental token matches on unrelated topics
        if not has_exact_fts_hit:
            if best_cosine < min_cosine:
                return []
        else:
            if best_term_coverage < 0.5 and best_cosine < (min_cosine * 0.75):
                return []

        scored_turns.sort(key=lambda t: (t.rrf_score, t.timestamp_utc), reverse=True)

        grouped: dict[str, list[RetrievedTurn]] = {}
        for turn in scored_turns:
            grouped.setdefault(turn.episode_id, []).append(turn)

        episode_ids = list(grouped.keys())
        placeholders = ",".join("?" for _ in episode_ids)
        async with self._vault.read_connection() as conn:
            ep_cur = await conn.execute(
                f"""
                SELECT episode_id, local_date, time_bucket, started_at_utc, ended_at_utc, topic_summary
                FROM episodes
                WHERE episode_id IN ({placeholders});
                """,
                episode_ids,
            )
            ep_rows = {str(r["episode_id"]): r for r in await ep_cur.fetchall()}

        clusters: list[EpisodeCluster] = []
        for ep_id, turns in grouped.items():
            ep_meta = ep_rows.get(ep_id)
            turns_chronological = sorted(turns, key=lambda t: t.timestamp_utc)
            top_rrf = max(t.rrf_score for t in turns)
            cos_values = [
                t.cosine_similarity for t in turns if t.cosine_similarity is not None
            ]
            max_cos = max(cos_values) if cos_values else None

            clusters.append(
                EpisodeCluster(
                    episode_id=ep_id,
                    local_date=(
                        str(ep_meta["local_date"])
                        if ep_meta
                        else turns_chronological[0].local_date
                    ),
                    time_bucket=(
                        str(ep_meta["time_bucket"])
                        if ep_meta
                        else turns_chronological[0].time_bucket
                    ),
                    started_at_utc=(
                        str(ep_meta["started_at_utc"])
                        if ep_meta
                        else turns_chronological[0].timestamp_utc
                    ),
                    ended_at_utc=(
                        str(ep_meta["ended_at_utc"])
                        if ep_meta
                        else turns_chronological[-1].timestamp_utc
                    ),
                    topic_summary=(
                        str(ep_meta["topic_summary"])
                        if ep_meta and ep_meta["topic_summary"]
                        else None
                    ),
                    top_rrf_score=top_rrf,
                    max_cosine_similarity=max_cos,
                    turns=turns_chronological,
                )
            )

        clusters.sort(key=lambda c: (c.top_rrf_score, c.ended_at_utc), reverse=True)
        return clusters[:max_episodes]

    async def chronological_lookup(
        self,
        *,
        window: TemporalWindow | None = None,
        limit: int = 20,
    ) -> list[EpisodeCluster]:
        """Pure time-window retrieval with zero keyword/vector dependency (Edge Case 4)."""
        async with self._vault.read_connection() as conn:
            if window is not None:
                clauses = ["c.timestamp_utc BETWEEN ? AND ?"]
                params: list[object] = [window.start_utc, window.end_utc]
                if window.time_bucket is not None:
                    clauses.append("c.time_bucket = ?")
                    params.append(window.time_bucket)

                cur = await conn.execute(
                    f"""
                    SELECT
                        c.id AS row_id, c.episode_id, c.role, c.resolved_content,
                        c.timestamp_utc, c.local_date, c.time_bucket,
                        e.started_at_utc, e.ended_at_utc, e.topic_summary
                    FROM conversations c
                    JOIN episodes e ON e.episode_id = c.episode_id
                    WHERE {' AND '.join(clauses)}
                    ORDER BY c.timestamp_utc ASC
                    LIMIT ?;
                    """,
                    [*params, limit],
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT
                        c.id AS row_id, c.episode_id, c.role, c.resolved_content,
                        c.timestamp_utc, c.local_date, c.time_bucket,
                        e.started_at_utc, e.ended_at_utc, e.topic_summary
                    FROM conversations c
                    JOIN episodes e ON e.episode_id = c.episode_id
                    WHERE c.episode_id = (
                        SELECT episode_id FROM episodes ORDER BY ended_at_utc DESC LIMIT 1
                    )
                    ORDER BY c.timestamp_utc ASC
                    LIMIT ?;
                    """,
                    [limit],
                )
            rows = await cur.fetchall()

        if not rows:
            return []

        grouped: dict[str, list[RetrievedTurn]] = {}
        ep_info: dict[str, dict[str, str | None]] = {}

        for r in rows:
            ep_id = str(r["episode_id"])
            ep_info[ep_id] = {
                "local_date": str(r["local_date"]),
                "time_bucket": str(r["time_bucket"]),
                "started_at_utc": str(r["started_at_utc"]),
                "ended_at_utc": str(r["ended_at_utc"]),
                "topic_summary": (
                    str(r["topic_summary"]) if r["topic_summary"] else None
                ),
            }
            grouped.setdefault(ep_id, []).append(
                RetrievedTurn(
                    row_id=int(r["row_id"]),
                    episode_id=ep_id,
                    role=str(r["role"]),
                    content=str(r["resolved_content"]),
                    timestamp_utc=str(r["timestamp_utc"]),
                    local_date=str(r["local_date"]),
                    time_bucket=str(r["time_bucket"]),
                    rrf_score=1.0,
                    cosine_similarity=None,
                    bm25_rank=None,
                    vec_rank=None,
                )
            )

        clusters: list[EpisodeCluster] = []
        for ep_id, turns in grouped.items():
            info = ep_info[ep_id]
            clusters.append(
                EpisodeCluster(
                    episode_id=ep_id,
                    local_date=str(info["local_date"]),
                    time_bucket=str(info["time_bucket"]),
                    started_at_utc=str(info["started_at_utc"]),
                    ended_at_utc=str(info["ended_at_utc"]),
                    topic_summary=info["topic_summary"],
                    top_rrf_score=1.0,
                    max_cosine_similarity=None,
                    turns=turns,
                )
            )

        clusters.sort(key=lambda c: c.started_at_utc)
        return clusters

    async def aggregate_mentions(
        self,
        term: str,
        *,
        window: TemporalWindow | None = None,
        role: Literal["user", "assistant", "all"] = "user",
    ) -> AggregationResult:
        """Exact SQL COUNT(*) over FTS5 full-corpus matches (Edge Case 8)."""
        fts_expr = sanitize_fts5_query(term)
        if not fts_expr:
            return AggregationResult(
                term=term,
                total_matching_messages=0,
                distinct_episodes=0,
                by_local_date=[],
            )

        clauses = ["conversations_fts MATCH ?"]
        params: list[object] = [fts_expr]

        if role != "all":
            clauses.append("c.role = ?")
            params.append(role)
        if window is not None:
            clauses.append("c.timestamp_utc BETWEEN ? AND ?")
            params.extend([window.start_utc, window.end_utc])

        where_sql = " AND ".join(clauses)

        async with self._vault.read_connection() as conn:
            summary_cur = await conn.execute(
                f"""
                SELECT COUNT(*) AS msg_count, COUNT(DISTINCT c.episode_id) AS ep_count
                FROM conversations_fts f
                JOIN conversations c ON c.id = f.rowid
                WHERE {where_sql};
                """,
                params,
            )
            summary = await summary_cur.fetchone()

            daily_cur = await conn.execute(
                f"""
                SELECT c.local_date AS d, COUNT(*) AS cnt
                FROM conversations_fts f
                JOIN conversations c ON c.id = f.rowid
                WHERE {where_sql}
                GROUP BY c.local_date
                ORDER BY c.local_date ASC;
                """,
                params,
            )
            daily_rows = await daily_cur.fetchall()

        return AggregationResult(
            term=term,
            total_matching_messages=int(summary["msg_count"]) if summary else 0,
            distinct_episodes=int(summary["ep_count"]) if summary else 0,
            by_local_date=[(str(r["d"]), int(r["cnt"])) for r in daily_rows],
        )