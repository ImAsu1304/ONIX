from __future__ import annotations

import json
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from typing import Final, Literal

import aiosqlite

from src.core.config import CognitiveConfig
from src.memory.temporal import to_utc_iso
from src.memory.vault import OnixVault

ProfileCategory = Literal[
    "PREFERENCE", "CONVICTION", "SCHEDULE_RULE", "IDENTITY", "GOAL"
]
EntityType = Literal["PERSON", "PROJECT", "PLACE", "ORG", "SYSTEM"]
LoopType = Literal["COMMITMENT", "REMINDER", "DEADLINE"]
MutationOutcome = Literal[
    "APPLIED",
    "NOOP_ALREADY_KNOWN",
    "SUPERSEDED_AND_APPLIED",
    "PENDING_GUARD",
    "CLARIFICATION_NEEDED",
    "SKIPPED_NON_FACTUAL",
]

SemanticDuplicateChecker = Callable[[str, list[tuple[str, str]]], Awaitable[str | None]]

_SINGLE_VALUE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "honorific_address",
        "location",
        "wake_time",
        "sleep_time",
        "current_semester",
        "primary_os",
        "primary_gpu",
    }
)

_VENTING_KEY_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(current_feeling|mood|frustrat|intent_to_stop|temporary)", re.IGNORECASE
)
_VENTING_VAL_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"\b(hate|never again|right now|so frustrated|quit coding|give up)\b",
    re.IGNORECASE,
)
_NOISE_LOOP_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(identity of|unknown|add .* as favorite|user expresses|frustration with|create a profile|update profile|"
    r"^\s*(?:tell\s+(?:me\s+)?a\s+(?:joke|short\s+story|story)|retrieve\s+stored|list\s+all|show\s+me|explain\s+how|translate\b))",
    re.IGNORECASE,
)
_LOOP_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:please\s+)?(?:follow[- ]up\s+reminder\s+(?:for|to)\s+|remind\s+me(?:\s+again)?\s+to\s+|remember\s+to\s+|don't\s+forget\s+to\s+|do\s+not\s+forget\s+to\s+|i\s+(?:need|have|must)\s+to\s+)",
    re.IGNORECASE,
)
_LOOP_TIME_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"\s*(?:\b(?:by\s+|at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?(?:\s*ist|\s*utc)?|tonight|today|tomorrow|this\s+(?:morning|afternoon|evening|night))\b\s*)+$",
    re.IGNORECASE,
)
_LOOP_NOUN_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"\s*\b(?:reminders?|commitments?|deadlines?|tasks?)\b\s*$",
    re.IGNORECASE,
)

_IGNORED_PROPER_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "i",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "ist",
        "utc",
        "am",
        "pm",
    }
)


def normalize_key(raw_key: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw_key.strip().lower()).strip("_")
    return cleaned or "general_note"


def normalize_text(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip().lower())


def strip_loop_boilerplate(raw: str) -> str:
    text = raw.strip().rstrip(".")
    for _ in range(2):
        text = _LOOP_PREFIX_RE.sub("", text).strip()
        text = _LOOP_TIME_SUFFIX_RE.sub("", text).strip()
        stripped_noun = _LOOP_NOUN_SUFFIX_RE.sub("", text).strip()
        if stripped_noun:
            text = stripped_noun
    return text or raw.strip()


def canonical_loop_text(raw: str) -> str:
    return normalize_text(strip_loop_boilerplate(raw))


def extract_numeric_tokens(text: str) -> list[str]:
    return re.findall(r"\d+", text)


def extract_proper_entity_tokens(raw_desc: str) -> frozenset[str]:
    """Extracts proper nouns/acronyms/CamelCase identifiers (excluding sentence-initial verbs)."""
    core = strip_loop_boilerplate(raw_desc)
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", core)
    entities: set[str] = set()
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if low in _IGNORED_PROPER_TOKENS:
            continue
        is_camel_or_acronym = any(c.isupper() for c in tok[1:]) or tok.isupper()
        if idx == 0 and not is_camel_or_acronym:
            continue
        if tok[0].isupper() or is_camel_or_acronym:
            entities.add(low)
    return frozenset(entities)


def classify_loop_pair(
    existing_desc: str, new_desc: str
) -> Literal["EXACT_DUP", "DISTINCT", "AMBIGUOUS_CANDIDATE"]:
    """
    Stage 1 deterministic gate:
    - Never merges tasks whose numeric identifiers (Phase 3 vs Phase 4) or proper entities (Raj vs Ram) differ.
    - Immediately deduplicates near-identical phrasing with matching numbers & entities.
    - Flags moderate semantic overlap with compatible numbers/entities for Stage 2 LLM adjudication.
    """
    canon_existing = canonical_loop_text(existing_desc)
    canon_new = canonical_loop_text(new_desc)

    if extract_numeric_tokens(canon_existing) != extract_numeric_tokens(canon_new):
        return "DISTINCT"

    ent_existing = extract_proper_entity_tokens(existing_desc)
    ent_new = extract_proper_entity_tokens(new_desc)
    if (ent_existing or ent_new) and ent_existing != ent_new:
        return "DISTINCT"

    existing_tokens = set(re.findall(r"[a-z0-9]+", canon_existing))
    new_tokens = set(re.findall(r"[a-z0-9]+", canon_new))
    token_overlap = (
        len(new_tokens & existing_tokens)
        / max(1, min(len(new_tokens), len(existing_tokens)))
        if new_tokens and existing_tokens
        else 0.0
    )
    sim = similarity_ratio(canon_existing, canon_new)

    if sim >= 0.88 or token_overlap >= 0.90:
        return "EXACT_DUP"
    if sim >= 0.42 or token_overlap >= 0.45:
        return "AMBIGUOUS_CANDIDATE"
    return "DISTINCT"


def loops_refer_to_same_task(existing_desc: str, new_desc: str) -> bool:
    return classify_loop_pair(existing_desc, new_desc) == "EXACT_DUP"


def similarity_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


@dataclass(frozen=True, slots=True)
class GuardedMutationResult:
    outcome: MutationOutcome
    record_id: str | None
    message: str
    clarification_prompt: str | None = None


class MemoryGuardEngine:
    """
    Deterministic pre-write state machine:
    1. Two-stage hybrid deduplication (hard numeric/entity gate + semantic paraphrase adjudicator).
    2. Merges multi-facet entity updates onto a single canonical entity node.
    3. Protects against emotional venting, sarcasm, and silent sentiment flips.
    4. Persists and deterministically resolves SQLite-backed clarification prompts.
    """

    def __init__(
        self,
        vault: OnixVault,
        config: CognitiveConfig,
        *,
        semantic_duplicate_checker: SemanticDuplicateChecker | None = None,
    ) -> None:
        self._vault = vault
        self._cfg = config
        self._semantic_checker = semantic_duplicate_checker

    def set_semantic_duplicate_checker(
        self, checker: SemanticDuplicateChecker | None
    ) -> None:
        self._semantic_checker = checker

    async def upsert_profile_fact(
        self,
        *,
        category: ProfileCategory,
        fact_key: str,
        fact_value: str,
        source_episode_id: str | None = None,
        confidence: float = 1.0,
        is_explicit_correction: bool = False,
        is_venting: bool = False,
        is_sarcastic_or_hypothetical: bool = False,
        now_utc: datetime | None = None,
    ) -> GuardedMutationResult:
        if is_sarcastic_or_hypothetical:
            return GuardedMutationResult(
                outcome="SKIPPED_NON_FACTUAL",
                record_id=None,
                message="Ignored hypothetical or sarcastic statement.",
            )

        ref_utc = (now_utc or datetime.now(UTC)).astimezone(UTC)
        now_iso = to_utc_iso(ref_utc)
        norm_key = normalize_key(fact_key)
        clean_val = fact_value.strip()
        if not clean_val:
            return GuardedMutationResult(
                outcome="SKIPPED_NON_FACTUAL",
                record_id=None,
                message="Empty fact value skipped.",
            )

        if _VENTING_KEY_PATTERNS.search(norm_key) or _VENTING_VAL_PATTERNS.search(
            clean_val
        ):
            is_venting = True

        topic_key = f"profile:{norm_key}"

        async with self._vault.write_transaction() as conn:
            cur = await conn.execute(
                """
                SELECT fact_id, fact_value, status
                FROM creator_profile
                WHERE fact_key = ? AND status IN ('ACTIVE', 'PENDING_GUARD');
                """,
                (norm_key,),
            )
            existing_rows = await cur.fetchall()

            for row in existing_rows:
                if (
                    row["status"] == "ACTIVE"
                    and similarity_ratio(str(row["fact_value"]), clean_val) >= 0.92
                ):
                    await self._resolve_clarification_tx(conn, topic_key, now_iso)
                    return GuardedMutationResult(
                        outcome="NOOP_ALREADY_KNOWN",
                        record_id=str(row["fact_id"]),
                        message=f"Already known: {norm_key} = {row['fact_value']}",
                    )

            active_rows = [r for r in existing_rows if r["status"] == "ACTIVE"]
            is_single_truth = norm_key in _SINGLE_VALUE_KEYS or category in (
                "IDENTITY",
                "SCHEDULE_RULE",
            )

            if is_venting:
                fact_id = f"fact_{uuid.uuid4().hex[:12]}"
                expires_iso = to_utc_iso(
                    ref_utc + timedelta(hours=self._cfg.guard_expiry_hours)
                )
                await conn.execute(
                    """
                    INSERT INTO creator_profile (
                        fact_id, category, fact_key, fact_value, confidence, status,
                        guard_reason, guard_expires_at_utc, valid_from_utc, source_episode_id
                    )
                    VALUES (?, ?, ?, ?, ?, 'PENDING_GUARD', ?, ?, ?, ?);
                    """,
                    (
                        fact_id,
                        category,
                        norm_key,
                        clean_val,
                        confidence,
                        "EMOTIONAL_VENTING",
                        expires_iso,
                        now_iso,
                        source_episode_id,
                    ),
                )
                return GuardedMutationResult(
                    outcome="PENDING_GUARD",
                    record_id=fact_id,
                    message=f"Quarantined venting mutation for {norm_key}.",
                )

            if is_single_truth and active_rows:
                if is_explicit_correction or category == "GOAL":
                    for old in active_rows:
                        await conn.execute(
                            """
                            UPDATE creator_profile
                            SET status = 'SUPERSEDED', valid_to_utc = ?
                            WHERE fact_id = ?;
                            """,
                            (now_iso, str(old["fact_id"])),
                        )
                    fact_id = f"fact_{uuid.uuid4().hex[:12]}"
                    await conn.execute(
                        """
                        INSERT INTO creator_profile (
                            fact_id, category, fact_key, fact_value, confidence, status,
                            valid_from_utc, source_episode_id
                        )
                        VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?);
                        """,
                        (
                            fact_id,
                            category,
                            norm_key,
                            clean_val,
                            confidence,
                            now_iso,
                            source_episode_id,
                        ),
                    )
                    await self._resolve_clarification_tx(conn, topic_key, now_iso)
                    return GuardedMutationResult(
                        outcome="SUPERSEDED_AND_APPLIED",
                        record_id=fact_id,
                        message=f"Updated {norm_key} -> {clean_val} (superseded prior value).",
                    )

                prior_val = str(active_rows[0]["fact_value"])
                fact_id = f"fact_{uuid.uuid4().hex[:12]}"
                expires_iso = to_utc_iso(
                    ref_utc + timedelta(hours=self._cfg.guard_expiry_hours)
                )
                prompt_text = (
                    f"Earlier you mentioned your {norm_key.replace('_', ' ')} was '{prior_val}', "
                    f"{self._cfg.default_honorific}—would you like me to update that to '{clean_val}'?"
                )
                await conn.execute(
                    """
                    INSERT INTO creator_profile (
                        fact_id, category, fact_key, fact_value, confidence, status,
                        guard_reason, guard_expires_at_utc, valid_from_utc, source_episode_id
                    )
                    VALUES (?, ?, ?, ?, ?, 'PENDING_GUARD', ?, ?, ?, ?);
                    """,
                    (
                        fact_id,
                        category,
                        norm_key,
                        clean_val,
                        confidence,
                        f"CONFLICTS_WITH:{prior_val}",
                        expires_iso,
                        now_iso,
                        source_episode_id,
                    ),
                )
                await self._open_clarification_tx(conn, topic_key, prompt_text, now_iso)
                return GuardedMutationResult(
                    outcome="PENDING_GUARD",
                    record_id=fact_id,
                    message=f"Contradiction detected on {norm_key}: prior='{prior_val}' vs new='{clean_val}'.",
                    clarification_prompt=prompt_text,
                )

            fact_id = f"fact_{uuid.uuid4().hex[:12]}"
            await conn.execute(
                """
                INSERT INTO creator_profile (
                    fact_id, category, fact_key, fact_value, confidence, status,
                    valid_from_utc, source_episode_id
                )
                VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?);
                """,
                (
                    fact_id,
                    category,
                    norm_key,
                    clean_val,
                    confidence,
                    now_iso,
                    source_episode_id,
                ),
            )
            await self._resolve_clarification_tx(conn, topic_key, now_iso)
            return GuardedMutationResult(
                outcome="APPLIED",
                record_id=fact_id,
                message=f"Stored {norm_key} = {clean_val}",
            )

    async def upsert_entity_and_attribute(
        self,
        *,
        canonical_name: str,
        entity_type: EntityType,
        attribute_key: str | None = None,
        attribute_value: str | None = None,
        event_date: str | None = None,
        alias: str | None = None,
        has_sufficient_context: bool = True,
        sentiment_polarity: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"] = "NEUTRAL",
        is_explicit_correction: bool = False,
        source_episode_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> GuardedMutationResult:
        clean_name = canonical_name.strip()
        if not clean_name:
            return GuardedMutationResult(
                outcome="SKIPPED_NON_FACTUAL",
                record_id=None,
                message="Empty entity name skipped.",
            )

        ref_utc = (now_utc or datetime.now(UTC)).astimezone(UTC)
        now_iso = to_utc_iso(ref_utc)
        entity_topic_key = f"entity:{normalize_key(clean_name)}"

        async with self._vault.write_transaction() as conn:
            matched_entity = await self._find_matching_entity(conn, clean_name)

            if (
                matched_entity is None
                and not has_sufficient_context
                and entity_type == "PERSON"
            ):
                prompt_text = (
                    f"You mentioned {clean_name}, {self._cfg.default_honorific}—"
                    f"who is {clean_name} (a friend, teammate, or a player/artist you follow)?"
                )
                await self._open_clarification_tx(
                    conn, entity_topic_key, prompt_text, now_iso
                )
                return GuardedMutationResult(
                    outcome="CLARIFICATION_NEEDED",
                    record_id=None,
                    message=f"Insufficient context for new person '{clean_name}'.",
                    clarification_prompt=prompt_text,
                )

            if matched_entity is None:
                entity_id = f"ent_{uuid.uuid4().hex[:12]}"
                aliases = [alias.strip()] if alias and alias.strip() else []
                await conn.execute(
                    """
                    INSERT INTO entities (entity_id, canonical_name, aliases_json, entity_type, last_mentioned_at_utc)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (entity_id, clean_name, json.dumps(aliases), entity_type, now_iso),
                )
            else:
                entity_id = str(matched_entity["entity_id"])
                existing_aliases: list[str] = json.loads(
                    str(matched_entity["aliases_json"])
                )
                if (
                    alias
                    and alias.strip()
                    and all(similarity_ratio(alias, a) < 0.92 for a in existing_aliases)
                    and similarity_ratio(alias, str(matched_entity["canonical_name"]))
                    < 0.92
                ):
                    existing_aliases.append(alias.strip())
                await conn.execute(
                    """
                    UPDATE entities
                    SET aliases_json = ?, last_mentioned_at_utc = ?
                    WHERE entity_id = ?;
                    """,
                    (json.dumps(existing_aliases), now_iso, entity_id),
                )

            await self._resolve_clarification_tx(conn, entity_topic_key, now_iso)

            if not attribute_key or not attribute_value or not attribute_value.strip():
                return GuardedMutationResult(
                    outcome="APPLIED",
                    record_id=entity_id,
                    message=f"Tracked entity '{clean_name}' ({entity_type}).",
                )

            norm_attr_key = normalize_key(attribute_key)
            clean_attr_val = attribute_value.strip()

            cur = await conn.execute(
                """
                SELECT attr_id, attribute_key, attribute_value, status
                FROM entity_attributes
                WHERE entity_id = ? AND status = 'ACTIVE';
                """,
                (entity_id,),
            )
            active_attrs = await cur.fetchall()

            for attr in active_attrs:
                if (
                    str(attr["attribute_key"]) == norm_attr_key
                    and similarity_ratio(str(attr["attribute_value"]), clean_attr_val)
                    >= 0.92
                ):
                    return GuardedMutationResult(
                        outcome="NOOP_ALREADY_KNOWN",
                        record_id=str(attr["attr_id"]),
                        message=f"Already recorded for {clean_name}: {norm_attr_key}={clean_attr_val}",
                    )

            existing_domains = [
                str(a["attribute_value"]).lower()
                for a in active_attrs
                if str(a["attribute_key"]) in ("relation", "domain", "role")
            ]
            if (
                matched_entity is not None
                and entity_type == "PERSON"
                and any(
                    d in ("friend", "close_friend", "classmate", "family", "colleague")
                    for d in existing_domains
                )
                and norm_attr_key == "domain"
                and clean_attr_val.lower()
                in ("musician", "singer", "cricketer", "footballer", "actor")
            ):
                domain_topic = f"entity_domain:{normalize_key(clean_name)}"
                prompt_text = (
                    f"I have {clean_name} noted as your contact, {self._cfg.default_honorific}—"
                    f"are you referring to your friend {clean_name}, or a different {clean_attr_val}?"
                )
                await self._open_clarification_tx(
                    conn, domain_topic, prompt_text, now_iso
                )
                return GuardedMutationResult(
                    outcome="CLARIFICATION_NEEDED",
                    record_id=entity_id,
                    message=f"Domain collision on existing contact '{clean_name}'.",
                    clarification_prompt=prompt_text,
                )

            positive_traits = [
                str(a["attribute_value"])
                for a in active_attrs
                if str(a["attribute_key"]) in ("liked_trait", "positive_note")
            ]
            if (
                sentiment_polarity == "NEGATIVE"
                and positive_traits
                and not is_explicit_correction
            ):
                attr_id = f"attr_{uuid.uuid4().hex[:12]}"
                expires_iso = to_utc_iso(
                    ref_utc + timedelta(hours=self._cfg.guard_expiry_hours)
                )
                flip_topic = f"entity_flip:{normalize_key(clean_name)}"
                prompt_text = (
                    f"Earlier you mentioned you liked {clean_name}'s {', '.join(positive_traits)}, "
                    f"{self._cfg.default_honorific}—did something happen, or has something changed?"
                )
                await conn.execute(
                    """
                    INSERT INTO entity_attributes (
                        attr_id, entity_id, attribute_key, attribute_value, event_date, status,
                        guard_reason, guard_expires_at_utc, valid_from_utc, source_episode_id
                    )
                    VALUES (?, ?, ?, ?, ?, 'PENDING_GUARD', ?, ?, ?, ?);
                    """,
                    (
                        attr_id,
                        entity_id,
                        norm_attr_key,
                        clean_attr_val,
                        event_date,
                        f"SENTIMENT_FLIP_AGAINST:{','.join(positive_traits)}",
                        expires_iso,
                        now_iso,
                        source_episode_id,
                    ),
                )
                await self._open_clarification_tx(
                    conn, flip_topic, prompt_text, now_iso
                )
                return GuardedMutationResult(
                    outcome="PENDING_GUARD",
                    record_id=attr_id,
                    message=f"Sentiment flip quarantined for {clean_name}.",
                    clarification_prompt=prompt_text,
                )

            attr_id = f"attr_{uuid.uuid4().hex[:12]}"
            await conn.execute(
                """
                INSERT INTO entity_attributes (
                    attr_id, entity_id, attribute_key, attribute_value, event_date,
                    status, valid_from_utc, source_episode_id
                )
                VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?);
                """,
                (
                    attr_id,
                    entity_id,
                    norm_attr_key,
                    clean_attr_val,
                    event_date,
                    now_iso,
                    source_episode_id,
                ),
            )
            await self._resolve_clarification_tx(
                conn, f"entity_domain:{normalize_key(clean_name)}", now_iso
            )
            await self._resolve_clarification_tx(
                conn, f"entity_flip:{normalize_key(clean_name)}", now_iso
            )
            return GuardedMutationResult(
                outcome="APPLIED",
                record_id=attr_id,
                message=f"Attached {norm_attr_key}='{clean_attr_val}' to {clean_name}.",
            )

    async def upsert_open_loop(
        self,
        *,
        description: str,
        loop_type: LoopType = "REMINDER",
        due_at_utc: str | None = None,
        priority: int = 2,
        source_episode_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> GuardedMutationResult:
        """Two-stage hybrid open-loop writer: hard numeric/entity gate + semantic paraphrase adjudicator."""
        clean_desc = description.strip()
        if not clean_desc or _NOISE_LOOP_PATTERNS.search(clean_desc):
            return GuardedMutationResult(
                outcome="SKIPPED_NON_FACTUAL",
                record_id=None,
                message="Skipped non-actionable or assistant-directed request.",
            )

        now_iso = to_utc_iso((now_utc or datetime.now(UTC)).astimezone(UTC))

        async with self._vault.read_connection() as conn:
            cur = await conn.execute(
                "SELECT id, description, due_at_utc FROM open_loops WHERE status IN ('OPEN', 'SNOOZED');"
            )
            open_rows = await cur.fetchall()

        ambiguous_candidates: list[tuple[str, str]] = []
        matched_row: aiosqlite.Row | None = None

        for row in open_rows:
            verdict = classify_loop_pair(str(row["description"]), clean_desc)
            if verdict == "EXACT_DUP":
                matched_row = row
                break
            if verdict == "AMBIGUOUS_CANDIDATE":
                ambiguous_candidates.append((str(row["id"]), str(row["description"])))

        if (
            matched_row is None
            and ambiguous_candidates
            and self._semantic_checker is not None
        ):
            semantic_match_id = await self._semantic_checker(
                clean_desc, ambiguous_candidates
            )
            if semantic_match_id:
                for row in open_rows:
                    if str(row["id"]) == semantic_match_id:
                        matched_row = row
                        break

        async with self._vault.write_transaction() as conn:
            if matched_row is not None:
                if due_at_utc and due_at_utc != matched_row["due_at_utc"]:
                    await conn.execute(
                        "UPDATE open_loops SET due_at_utc = ?, status = 'OPEN' WHERE id = ?;",
                        (due_at_utc, str(matched_row["id"])),
                    )
                    return GuardedMutationResult(
                        outcome="SUPERSEDED_AND_APPLIED",
                        record_id=str(matched_row["id"]),
                        message=f"Updated due time on existing open loop: {matched_row['description']}",
                    )
                return GuardedMutationResult(
                    outcome="NOOP_ALREADY_KNOWN",
                    record_id=str(matched_row["id"]),
                    message=f"Open loop already active: {matched_row['description']}",
                )

            loop_id = f"loop_{uuid.uuid4().hex[:12]}"
            clamped_priority = max(1, min(3, int(priority)))
            await conn.execute(
                """
                INSERT INTO open_loops (
                    id, description, loop_type, status, due_at_utc, priority,
                    source_episode_id, created_at_utc
                )
                VALUES (?, ?, ?, 'OPEN', ?, ?, ?, ?);
                """,
                (
                    loop_id,
                    clean_desc,
                    loop_type,
                    due_at_utc,
                    clamped_priority,
                    source_episode_id,
                    now_iso,
                ),
            )
            return GuardedMutationResult(
                outcome="APPLIED",
                record_id=loop_id,
                message=f"Created {loop_type}: {clean_desc}",
            )

    async def record_unanchored_pronoun_clarification(
        self,
        *,
        pronoun: str,
        now_utc: datetime | None = None,
    ) -> str:
        ref_utc = (now_utc or datetime.now(UTC)).astimezone(UTC)
        now_iso = to_utc_iso(ref_utc)
        clean_p = pronoun.strip().lower() or "someone"
        prompt_text = (
            f"You mentioned '{clean_p}', {self._cfg.default_honorific}—"
            f"who or what are you referring to?"
        )
        async with self._vault.write_transaction() as conn:
            await self._open_clarification_tx(
                conn, f"pronoun:{clean_p}", prompt_text, now_iso
            )
        return prompt_text

    async def resolve_all_open_pronoun_clarifications(
        self,
        *,
        now_utc: datetime | None = None,
    ) -> int:
        now_iso = to_utc_iso((now_utc or datetime.now(UTC)).astimezone(UTC))
        async with self._vault.write_transaction() as conn:
            cur = await conn.execute(
                """
                UPDATE pending_clarifications
                SET status = 'RESOLVED', resolved_at_utc = ?
                WHERE status = 'OPEN' AND topic_key LIKE 'pronoun:%';
                """,
                (now_iso,),
            )
            return cur.rowcount

    async def _open_clarification_tx(
        self,
        conn: aiosqlite.Connection,
        topic_key: str,
        question_text: str,
        now_iso: str,
    ) -> None:
        clar_id = f"clar_{uuid.uuid4().hex[:12]}"
        await conn.execute(
            """
            INSERT INTO pending_clarifications (
                clarification_id, topic_key, question_text, status, created_at_utc
            )
            VALUES (?, ?, ?, 'OPEN', ?)
            ON CONFLICT(topic_key) WHERE status = 'OPEN' DO UPDATE SET
                question_text = excluded.question_text,
                created_at_utc = excluded.created_at_utc;
            """,
            (clar_id, topic_key, question_text, now_iso),
        )

    async def _resolve_clarification_tx(
        self,
        conn: aiosqlite.Connection,
        topic_key: str,
        now_iso: str,
    ) -> None:
        await conn.execute(
            """
            UPDATE pending_clarifications
            SET status = 'RESOLVED', resolved_at_utc = ?
            WHERE topic_key = ? AND status = 'OPEN';
            """,
            (now_iso, topic_key),
        )

    async def _find_matching_entity(
        self,
        conn: aiosqlite.Connection,
        candidate_name: str,
    ) -> aiosqlite.Row | None:
        cur = await conn.execute(
            "SELECT entity_id, canonical_name, aliases_json, entity_type FROM entities;"
        )
        rows = await cur.fetchall()
        best_row: aiosqlite.Row | None = None
        best_score = 0.0

        for row in rows:
            names_to_check = [str(row["canonical_name"])]
            try:
                names_to_check.extend(json.loads(str(row["aliases_json"])))
            except json.JSONDecodeError:
                pass

            for name in names_to_check:
                score = similarity_ratio(candidate_name, name)
                if score >= self._cfg.entity_fuzzy_threshold and score > best_score:
                    best_score = score
                    best_row = row
        return best_row
