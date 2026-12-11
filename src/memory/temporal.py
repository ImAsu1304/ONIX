from __future__ import annotations

import calendar
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from src.core.config import MemoryConfig, RetrievalConfig
from src.memory.vault import OnixVault

TimeBucket = Literal["MORNING", "AFTERNOON", "EVENING", "LATE_NIGHT"]

_TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
}

_ONES_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}

_SINGLE_WORD_NUMBERS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fourty": "40",
    "fifty": "50",
}

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_WEEKDAY_MAP: dict[str, int] = {
    "mon": 0,
    "monday": 0,
    "tue": 1,
    "tues": 1,
    "tuesday": 1,
    "wed": 2,
    "wednesday": 2,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "thursday": 3,
    "fri": 4,
    "friday": 4,
    "sat": 5,
    "saturday": 5,
    "sun": 6,
    "sunday": 6,
}

_MONTH_NAMES_PATTERN = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_WEEKDAY_NAMES_PATTERN = "|".join(sorted(_WEEKDAY_MAP.keys(), key=len, reverse=True))

_COMPOUND_WORD_NUM_RE = re.compile(
    r"\b(twenty|thirty|forty|fourty|fifty)[\s-]+(one|two|three|four|five|six|seven|eight|nine)\b",
    re.IGNORECASE,
)
_UNIT_ARTICLE_RE = re.compile(
    r"\b(?:a|an)\s+(?=(?:minute|minutes|min|mins|hour|hours|hr|hrs|day|days|week|weeks|month|months)\b)",
    re.IGNORECASE,
)
_SPOKEN_HALF_PAST_RE = re.compile(r"\bhalf\s+past\s+(\d{1,2})\b", re.IGNORECASE)
_SPOKEN_QUARTER_PAST_RE = re.compile(r"\bquarter\s+past\s+(\d{1,2})\b", re.IGNORECASE)
_SPOKEN_QUARTER_TO_RE = re.compile(r"\bquarter\s+to\s+(\d{1,2})\b", re.IGNORECASE)
_SPOKEN_OH_MIN_RE = re.compile(r"\b(\d{1,2})\s+(?:oh|o)\s+(\d)\b", re.IGNORECASE)

_SPACE_TIME_MERIDIEM_RE = re.compile(
    r"\b([1-9]|1[0-9]|2[0-3])\s+([0-5]\d)\s*(a\.?m\.?|p\.?m\.?|o'?\s*clock)\b",
    re.IGNORECASE,
)
_SPACE_TIME_ANCHORED_RE = re.compile(
    rf"\b(at|around|by|for|morning|afternoon|evening|night|tonight|tomorrow|tmrw|today|yesterday|days?|weeks?|{_MONTH_NAMES_PATTERN}|{_WEEKDAY_NAMES_PATTERN})\s+([1-9]|1[0-9]|2[0-3])\s+([0-5]\d)\b(?!\s*(?:days?|hours?|hrs?|minutes?|mins?|weeks?|months?|{_MONTH_NAMES_PATTERN}|st|nd|rd|th)\b)",
    re.IGNORECASE,
)

_DAY_MONTH_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_NAMES_PATTERN})(?:\s*,?\s*(\d{{4}}))?\b",
    re.IGNORECASE,
)
_MONTH_DAY_RE = re.compile(
    rf"\b({_MONTH_NAMES_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b")
_ORDINAL_DAY_ONLY_RE = re.compile(
    r"\b(?:on\s+(?:the\s+)?)?(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE
)
_REL_OFFSET_RE = re.compile(
    r"\b(?:in|after)\s+(\d+)\s+(minute|minutes|min|mins|hour|hours|hr|hrs|day|days|week|weeks|month|months)\b",
    re.IGNORECASE,
)
_WEEKDAY_RE = re.compile(
    rf"\b(?:(this|next|coming|on)\s+)?({_WEEKDAY_NAMES_PATTERN})\b",
    re.IGNORECASE,
)
_CLOCK_RE = re.compile(
    r"\b(?:(?:at|on|by|around|for|morning|afternoon|evening|night|tonight)\s+)?(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?|o'?\s*clock|hrs?|hours?)?\b",
    re.IGNORECASE,
)


def to_utc_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc_iso(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def classify_time_bucket(local_dt: datetime) -> TimeBucket:
    hour = local_dt.hour
    if 0 <= hour < 5:
        return "LATE_NIGHT"
    if 5 <= hour < 12:
        return "MORNING"
    if 12 <= hour < 17:
        return "AFTERNOON"
    return "EVENING"


def _to_vault_time_bucket(
    bucket: TimeBucket,
) -> Literal["LATE_NIGHT", "MORNING", "AFTERNOON", "EVENING"]:
    """Maps 5-state TemporalContext bucket onto the 4-state SQLite CHECK constraint."""
    if bucket == "NIGHT":
        return "EVENING"
    return bucket


def _normalize_stt_time_text(text: str) -> str:
    """Normalizes STT spoken numbers and spoken clock expressions without altering unrelated words."""
    out = re.sub(r"\bo\s+clock\b", "o'clock", text, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:noon|midday)\b", "12:00 pm", out, flags=re.IGNORECASE)
    out = re.sub(r"\bmidnight\b", "12:00 am", out, flags=re.IGNORECASE)

    def _replace_compound(m: re.Match[str]) -> str:
        tens = _TENS_WORDS[m.group(1).lower()]
        ones = _ONES_WORDS[m.group(2).lower()]
        return str(tens + ones)

    out = _COMPOUND_WORD_NUM_RE.sub(_replace_compound, out)

    out = _UNIT_ARTICLE_RE.sub("1 ", out)
    for word, digit in _SINGLE_WORD_NUMBERS.items():
        out = re.sub(rf"\b{word}\b", digit, out, flags=re.IGNORECASE)

    out = _SPOKEN_HALF_PAST_RE.sub(lambda m: f"{int(m.group(1))}:30", out)
    out = _SPOKEN_QUARTER_PAST_RE.sub(lambda m: f"{int(m.group(1))}:15", out)

    def _replace_quarter_to(m: re.Match[str]) -> str:
        h = int(m.group(1))
        prev_h = 12 if h == 1 else (h - 1 if h > 1 else 23)
        return f"{prev_h}:45"

    out = _SPOKEN_QUARTER_TO_RE.sub(_replace_quarter_to, out)
    out = _SPOKEN_OH_MIN_RE.sub(lambda m: f"{int(m.group(1))}:0{int(m.group(2))}", out)

    out = _SPACE_TIME_MERIDIEM_RE.sub(
        lambda m: f"{int(m.group(1))}:{m.group(2)} {m.group(3)}", out
    )
    out = _SPACE_TIME_ANCHORED_RE.sub(
        lambda m: f"{m.group(1)} {int(m.group(2))}:{m.group(3)}", out
    )
    return out


def _resolve_12h_with_bucket(clock_hour: int, low_text: str) -> int:
    """Converts a 12-hour clock reading (1..12) to 24-hour time using explicit time-of-day cues."""
    if "morning" in low_text:
        return 0 if clock_hour == 12 else clock_hour
    if "afternoon" in low_text:
        if clock_hour == 12:
            return 12
        return clock_hour + 12 if 1 <= clock_hour <= 6 else clock_hour
    if "evening" in low_text:
        return 0 if clock_hour == 12 else clock_hour + 12
    if "night" in low_text or "tonight" in low_text:
        if clock_hour == 12:
            return 0
        if 1 <= clock_hour <= 4:
            return clock_hour
        return clock_hour + 12
    if 1 <= clock_hour <= 6:
        return clock_hour + 12
    if clock_hour == 12:
        return 12
    return clock_hour


def _safe_date(year: int, month: int, day: int) -> datetime.date:
    max_day = calendar.monthrange(year, month)[1]
    return datetime(year, month, min(day, max_day)).date()


def _add_months(year: int, month: int, delta_months: int) -> tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta_months
    return total // 12, (total % 12) + 1


@dataclass(frozen=True, slots=True)
class TemporalContext:
    now_utc: str
    local_dt: datetime
    local_iso: str
    local_date: str
    day_of_week: str
    time_bucket: TimeBucket
    is_late_night_crossover: bool = False


@dataclass(frozen=True, slots=True)
class TemporalWindow:
    label: str
    start_utc: str
    end_utc: str
    is_explicit: bool = True
    time_bucket: str | None = None


TimeWindow = TemporalWindow


class TemporalResolver:
    """Handles timezone-aware episodic boundaries, historical search windows, and future due timestamps."""

    def __init__(
        self, memory_cfg: MemoryConfig, retrieval_cfg: RetrievalConfig
    ) -> None:
        self._mem_cfg = memory_cfg
        self._ret_cfg = retrieval_cfg
        self._tz = ZoneInfo(memory_cfg.timezone)

    def current_context(self, now_utc: datetime | None = None) -> TemporalContext:
        utc_dt = (now_utc or datetime.now(UTC)).astimezone(UTC)
        local_dt = utc_dt.astimezone(self._tz)
        bucket = classify_time_bucket(local_dt)
        return TemporalContext(
            now_utc=to_utc_iso(utc_dt),
            local_dt=local_dt,
            local_iso=local_dt.replace(microsecond=0).isoformat(),
            local_date=local_dt.date().isoformat(),
            day_of_week=local_dt.strftime("%A"),
            time_bucket=bucket,
            is_late_night_crossover=(bucket == "LATE_NIGHT"),
        )

    def format_utc_to_local(self, raw_utc_iso: str | None) -> str:
        """Formats a stored UTC ISO timestamp into readable local date/time (e.g. '2026-12-06 9:00 PM IST')."""
        if not raw_utc_iso or not raw_utc_iso.strip():
            return "unscheduled"
        try:
            utc_dt = parse_utc_iso(raw_utc_iso)
            local_dt = utc_dt.astimezone(self._tz)
            tz_abbr = local_dt.tzname() or self._mem_cfg.timezone
            hour_12 = local_dt.hour % 12 or 12
            ampm = "AM" if local_dt.hour < 12 else "PM"
            return f"{local_dt.strftime('%Y-%m-%d')} {hour_12}:{local_dt.minute:02d} {ampm} {tz_abbr}"
        except Exception:
            return raw_utc_iso

    def resolve_due_timestamp(
        self,
        expression: str | None,
        now_utc: datetime | None = None,
    ) -> str | None:
        """
        Deterministically resolves future-oriented reminder/deadline expressions (including STT spoken times)
        into UTC ISO-8601 timestamps with smart forward rollover.
        """
        if not expression or not expression.strip():
            return None

        raw = expression.strip()
        if raw.lower() in {"none", "null", "unscheduled", "n/a"}:
            return None

        if "T" in raw and len(raw) >= 16:
            try:
                return to_utc_iso(parse_utc_iso(raw))
            except ValueError:
                pass

        utc_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
        local_now = utc_now.astimezone(self._tz)
        norm = _normalize_stt_time_text(raw)
        low = norm.lower()

        rel_match = _REL_OFFSET_RE.search(norm)
        if rel_match:
            qty = int(rel_match.group(1))
            unit = rel_match.group(2).lower()
            if unit.startswith("min"):
                return to_utc_iso(local_now + timedelta(minutes=qty))
            if unit.startswith(("hour", "hr")):
                return to_utc_iso(local_now + timedelta(hours=qty))

        cleaned_for_clock = norm
        for pat in (
            _ISO_DATE_RE,
            _SLASH_DATE_RE,
            _DAY_MONTH_RE,
            _MONTH_DAY_RE,
            _REL_OFFSET_RE,
            _ORDINAL_DAY_ONLY_RE,
        ):
            cleaned_for_clock = pat.sub(" ", cleaned_for_clock)

        (
            clock_hour,
            clock_min,
            meridiem,
            explicit_clock_found,
        ) = self._extract_clock(cleaned_for_clock)
        bucket_hour, bucket_min, explicit_bucket_found = self._extract_bucket(low)

        target_date = local_now.date()
        has_date_anchor = False
        year_was_explicit = False
        month_was_explicit = False

        iso_m = _ISO_DATE_RE.search(norm)
        slash_m = _SLASH_DATE_RE.search(norm)
        dm_m = _DAY_MONTH_RE.search(norm)
        md_m = _MONTH_DAY_RE.search(norm)

        if iso_m:
            y, m, d = int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3))
            target_date = _safe_date(y, m, d)
            has_date_anchor = True
            year_was_explicit = True
            month_was_explicit = True
        elif slash_m:
            first, second = int(slash_m.group(1)), int(slash_m.group(2))
            y_raw = slash_m.group(3)
            if first <= 12 and second > 12:
                month, day = first, second
            else:
                day, month = first, second
            month = max(1, min(12, month))
            if y_raw:
                y = int(y_raw) + 2000 if len(y_raw) == 2 else int(y_raw)
                year_was_explicit = True
            else:
                y = local_now.year
            target_date = _safe_date(y, month, day)
            has_date_anchor = True
            month_was_explicit = True
        elif dm_m or md_m:
            if dm_m:
                day = int(dm_m.group(1))
                month = _MONTH_MAP[dm_m.group(2).lower()]
                y_str = dm_m.group(3)
            else:
                assert md_m is not None
                month = _MONTH_MAP[md_m.group(1).lower()]
                day = int(md_m.group(2))
                y_str = md_m.group(3)

            if y_str:
                y = int(y_str)
                year_was_explicit = True
            else:
                y = local_now.year
            target_date = _safe_date(y, month, day)
            has_date_anchor = True
            month_was_explicit = True
        elif rel_match:
            qty = int(rel_match.group(1))
            unit = rel_match.group(2).lower()
            if unit.startswith("day"):
                target_date = local_now.date() + timedelta(days=qty)
                has_date_anchor = True
            elif unit.startswith("week"):
                target_date = local_now.date() + timedelta(weeks=qty)
                has_date_anchor = True
            elif unit.startswith("month"):
                ny, nm = _add_months(local_now.year, local_now.month, qty)
                target_date = _safe_date(ny, nm, local_now.day)
                has_date_anchor = True
        elif "day after tomorrow" in low or "overmorrow" in low:
            target_date = local_now.date() + timedelta(days=2)
            has_date_anchor = True
        elif "tomorrow" in low or "tmrw" in low:
            target_date = local_now.date() + timedelta(days=1)
            has_date_anchor = True
        elif any(
            tok in low
            for tok in (
                "today",
                "tonight",
                "this evening",
                "this morning",
                "this afternoon",
            )
        ):
            target_date = local_now.date()
            has_date_anchor = True
        else:
            wd_m = _WEEKDAY_RE.search(norm)
            ord_m = _ORDINAL_DAY_ONLY_RE.search(norm)
            if wd_m:
                qualifier = (wd_m.group(1) or "").lower()
                target_wd = _WEEKDAY_MAP[wd_m.group(2).lower()]
                days_ahead = (target_wd - local_now.weekday()) % 7
                if days_ahead == 0 and qualifier == "next":
                    days_ahead = 7
                target_date = local_now.date() + timedelta(days=days_ahead)
                has_date_anchor = True
            elif ord_m:
                day_num = int(ord_m.group(1))
                if 1 <= day_num <= 31:
                    target_date = _safe_date(local_now.year, local_now.month, day_num)
                    has_date_anchor = True

        if (
            not has_date_anchor
            and not explicit_clock_found
            and not explicit_bucket_found
        ):
            return None

        if explicit_clock_found:
            if meridiem in ("am", "pm"):
                hour_24 = clock_hour % 12
                if meridiem == "pm":
                    hour_24 += 12
                candidate = datetime(
                    target_date.year,
                    target_date.month,
                    target_date.day,
                    hour_24,
                    clock_min,
                    tzinfo=self._tz,
                )
                if not has_date_anchor and candidate <= local_now:
                    candidate = candidate + timedelta(days=1)
            elif clock_hour >= 13 or clock_hour == 0:
                candidate = datetime(
                    target_date.year,
                    target_date.month,
                    target_date.day,
                    clock_hour % 24,
                    clock_min,
                    tzinfo=self._tz,
                )
                if not has_date_anchor and candidate <= local_now:
                    candidate = candidate + timedelta(days=1)
            elif explicit_bucket_found:
                hour_24 = _resolve_12h_with_bucket(clock_hour, low)
                candidate = datetime(
                    target_date.year,
                    target_date.month,
                    target_date.day,
                    hour_24,
                    clock_min,
                    tzinfo=self._tz,
                )
                if not has_date_anchor and candidate <= local_now:
                    candidate = candidate + timedelta(days=1)
            elif not has_date_anchor:
                am_h = clock_hour % 12
                pm_h = am_h + 12
                cand_am = datetime(
                    target_date.year,
                    target_date.month,
                    target_date.day,
                    am_h,
                    clock_min,
                    tzinfo=self._tz,
                )
                cand_pm = datetime(
                    target_date.year,
                    target_date.month,
                    target_date.day,
                    pm_h,
                    clock_min,
                    tzinfo=self._tz,
                )
                if cand_am > local_now:
                    candidate = cand_am
                elif cand_pm > local_now:
                    candidate = cand_pm
                else:
                    candidate = cand_am + timedelta(days=1)
            else:
                hour_24 = _resolve_12h_with_bucket(clock_hour, low)
                candidate = datetime(
                    target_date.year,
                    target_date.month,
                    target_date.day,
                    hour_24,
                    clock_min,
                    tzinfo=self._tz,
                )
        elif explicit_bucket_found:
            candidate = datetime(
                target_date.year,
                target_date.month,
                target_date.day,
                bucket_hour,
                bucket_min,
                tzinfo=self._tz,
            )
            if target_date == local_now.date() and candidate <= local_now:
                bumped = (local_now + timedelta(hours=1)).replace(
                    minute=0, second=0, microsecond=0
                )
                if bumped.date() == local_now.date():
                    candidate = bumped
                else:
                    candidate = datetime(
                        local_now.year,
                        local_now.month,
                        local_now.day,
                        23,
                        30,
                        tzinfo=self._tz,
                    )
        else:
            candidate = datetime(
                target_date.year,
                target_date.month,
                target_date.day,
                9,
                0,
                tzinfo=self._tz,
            )

        if candidate <= local_now:
            if month_was_explicit and not year_was_explicit:
                rolled_date = _safe_date(
                    candidate.year + 1, candidate.month, candidate.day
                )
                candidate = candidate.replace(
                    year=rolled_date.year,
                    month=rolled_date.month,
                    day=rolled_date.day,
                )
            elif has_date_anchor and not month_was_explicit and not year_was_explicit:
                if _ORDINAL_DAY_ONLY_RE.search(norm) and not _WEEKDAY_RE.search(norm):
                    ny, nm = _add_months(candidate.year, candidate.month, 1)
                    rolled_date = _safe_date(ny, nm, candidate.day)
                    candidate = candidate.replace(
                        year=rolled_date.year,
                        month=rolled_date.month,
                        day=rolled_date.day,
                    )
                elif _WEEKDAY_RE.search(norm):
                    candidate = candidate + timedelta(days=7)
                elif not explicit_clock_found and not explicit_bucket_found:
                    candidate = candidate + timedelta(days=1)

        return to_utc_iso(candidate)

    @staticmethod
    def _extract_clock(text: str) -> tuple[int, int, str | None, bool]:
        last_match: tuple[int, int, str | None, bool] | None = None
        for m in _CLOCK_RE.finditer(text):
            raw_h = int(m.group(1))
            raw_m = int(m.group(2)) if m.group(2) is not None else 0
            suffix = (m.group(3) or "").lower().replace(".", "").strip()
            has_colon = m.group(2) is not None
            has_prefix = bool(
                re.match(
                    r"^(?:at|on|by|around|for|morning|afternoon|evening|night|tonight)\b",
                    m.group(0).strip(),
                    re.IGNORECASE,
                )
            )
            if not (has_colon or suffix or has_prefix):
                continue
            if raw_h > 23 or raw_m > 59:
                continue
            meridiem: str | None = None
            if suffix.startswith("am"):
                meridiem = "am"
            elif suffix.startswith("pm"):
                meridiem = "pm"
            last_match = (raw_h, raw_m, meridiem, True)
        return last_match if last_match is not None else (9, 0, None, False)

    @staticmethod
    def _extract_bucket(low_text: str) -> tuple[int, int, bool]:
        if "tonight" in low_text or "night" in low_text:
            return 21, 0, True
        if "evening" in low_text:
            return 18, 0, True
        if "afternoon" in low_text:
            return 14, 0, True
        if "morning" in low_text:
            return 9, 0, True
        return 9, 0, False

    def resolve_expression(
        self,
        expression: str,
        now_utc: datetime | None = None,
    ) -> TemporalWindow:
        """Resolves historical temporal expressions (including STT spoken times) into UTC ISO windows."""
        utc_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
        local_now = utc_now.astimezone(self._tz)
        raw_expr = expression.strip()

        if not raw_expr:
            start_local = local_now - timedelta(
                days=self._ret_cfg.default_lookback_days
            )
            return TemporalWindow(
                label="default_lookback",
                start_utc=to_utc_iso(start_local),
                end_utc=to_utc_iso(utc_now),
                is_explicit=False,
            )

        norm = _normalize_stt_time_text(raw_expr)
        low = norm.lower()
        today_start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)

        if (
            classify_time_bucket(local_now) == "LATE_NIGHT"
            and "yesterday" not in low
            and ("tonight" in low or "earlier" in low)
        ):
            return TemporalWindow(
                label="rolling_waking_session_crossover",
                start_utc=to_utc_iso(utc_now - timedelta(hours=8)),
                end_utc=to_utc_iso(utc_now),
                is_explicit=True,
            )

        if "couple" in low and "day" in low and "ago" in low:
            c_start = today_start - timedelta(days=4)
            c_end = today_start - timedelta(days=1) - timedelta(seconds=1)
            return TemporalWindow(
                label="couple_days_ago",
                start_utc=to_utc_iso(c_start),
                end_utc=to_utc_iso(c_end),
                is_explicit=True,
            )

        cleaned_clock = norm
        for pat in (
            _ISO_DATE_RE,
            _DAY_MONTH_RE,
            _MONTH_DAY_RE,
            re.compile(r"\b\d+\s+days?\s+ago\b", re.IGNORECASE),
        ):
            cleaned_clock = pat.sub(" ", cleaned_clock)
        clock_h, clock_m, meridiem, has_clock = self._extract_clock(cleaned_clock)

        def _narrow_day_with_clock(
            day_start: datetime,
            day_end: datetime,
            base_label: str,
        ) -> TemporalWindow | None:
            if not has_clock:
                return None
            if meridiem == "am":
                h24 = clock_h % 12
            elif meridiem == "pm":
                h24 = (clock_h % 12) + 12
            elif clock_h >= 13 or clock_h == 0:
                h24 = clock_h % 24
            elif any(
                w in low
                for w in ("morning", "afternoon", "evening", "night", "tonight")
            ):
                h24 = _resolve_12h_with_bucket(clock_h, low)
            else:
                return None

            center = day_start.replace(
                hour=h24, minute=clock_m, second=0, microsecond=0
            )
            w_start = max(day_start, center - timedelta(minutes=90))
            w_end = min(day_end, center + timedelta(minutes=90))
            return TemporalWindow(
                label=f"{base_label} around {h24:02d}:{clock_m:02d}",
                start_utc=to_utc_iso(w_start),
                end_utc=to_utc_iso(w_end),
                is_explicit=True,
            )

        if "yesterday" in low or "last night" in low:
            y_start = today_start - timedelta(days=1)
            y_end = today_start - timedelta(seconds=1)
            base_label = "yesterday"
            narrowed = _narrow_day_with_clock(y_start, y_end, base_label)
            if narrowed is not None:
                return narrowed

            if "morning" in low:
                y_start = y_start.replace(hour=5)
                y_end = y_start.replace(hour=11, minute=59, second=59)
                base_label = "yesterday morning"
            elif "afternoon" in low:
                y_start = y_start.replace(hour=12)
                y_end = y_start.replace(hour=16, minute=59, second=59)
                base_label = "yesterday afternoon"
            elif "evening" in low or "night" in low:
                y_start = y_start.replace(hour=17)
                y_end = today_start - timedelta(seconds=1)
                base_label = "yesterday evening"
            return TemporalWindow(
                label=base_label,
                start_utc=to_utc_iso(y_start),
                end_utc=to_utc_iso(y_end),
                is_explicit=True,
            )

        if "last week" in low or "past week" in low:
            w_start = today_start - timedelta(days=7)
            w_end = today_start - timedelta(seconds=1)
            return TemporalWindow(
                label="last week",
                start_utc=to_utc_iso(w_start),
                end_utc=to_utc_iso(w_end),
                is_explicit=True,
            )

        if "this week" in low:
            monday = today_start - timedelta(days=local_now.weekday())
            return TemporalWindow(
                label="this week",
                start_utc=to_utc_iso(monday),
                end_utc=to_utc_iso(utc_now),
                is_explicit=True,
            )

        if (
            "today" in low
            or "earlier" in low
            or "this morning" in low
            or "tonight" in low
        ):
            t_start = today_start
            t_end = local_now
            narrowed = _narrow_day_with_clock(
                today_start,
                today_start + timedelta(days=1) - timedelta(seconds=1),
                "today",
            )
            if narrowed is not None:
                return narrowed

            label = "today"
            if "morning" in low:
                t_start = today_start.replace(hour=5)
                t_end = min(
                    local_now, today_start.replace(hour=11, minute=59, second=59)
                )
                label = "this morning"
            elif "afternoon" in low:
                t_start = today_start.replace(hour=12)
                t_end = min(
                    local_now, today_start.replace(hour=16, minute=59, second=59)
                )
                label = "this afternoon"
            elif "evening" in low:
                t_start = today_start.replace(hour=17)
                t_end = min(
                    local_now, today_start.replace(hour=20, minute=59, second=59)
                )
                label = "this evening"
            return TemporalWindow(
                label=label,
                start_utc=to_utc_iso(t_start),
                end_utc=to_utc_iso(max(t_start, t_end)),
                is_explicit=True,
            )

        days_match = re.search(r"(\d+)\s+days?\s+ago", low)
        if days_match:
            d = int(days_match.group(1))
            d_start = today_start - timedelta(days=d)
            d_end = d_start + timedelta(days=1) - timedelta(seconds=1)
            base_label = f"{d} days ago"
            narrowed = _narrow_day_with_clock(d_start, d_end, base_label)
            if narrowed is not None:
                return narrowed
            return TemporalWindow(
                label=base_label,
                start_utc=to_utc_iso(d_start),
                end_utc=to_utc_iso(d_end),
                is_explicit=True,
            )

        iso_match = _ISO_DATE_RE.search(low)
        if iso_match:
            y, m, d = (
                int(iso_match.group(1)),
                int(iso_match.group(2)),
                int(iso_match.group(3)),
            )
            d_start = local_now.replace(
                year=y, month=m, day=d, hour=0, minute=0, second=0, microsecond=0
            )
            d_end = d_start + timedelta(days=1) - timedelta(seconds=1)
            base_label = f"{y:04d}-{m:02d}-{d:02d}"
            narrowed = _narrow_day_with_clock(d_start, d_end, base_label)
            if narrowed is not None:
                return narrowed
            return TemporalWindow(
                label=base_label,
                start_utc=to_utc_iso(d_start),
                end_utc=to_utc_iso(d_end),
                is_explicit=True,
            )

        dm_match = _DAY_MONTH_RE.search(norm)
        md_match = _MONTH_DAY_RE.search(norm)
        if dm_match or md_match:
            if dm_match:
                day = int(dm_match.group(1))
                month = _MONTH_MAP[dm_match.group(2).lower()]
                y_str = dm_match.group(3)
            else:
                assert md_match is not None
                month = _MONTH_MAP[md_match.group(1).lower()]
                day = int(md_match.group(2))
                y_str = md_match.group(3)

            if y_str:
                y = int(y_str)
            else:
                y = local_now.year
                if _safe_date(y, month, day) > local_now.date():
                    y -= 1
            target_d = _safe_date(y, month, day)
            d_start = local_now.replace(
                year=target_d.year,
                month=target_d.month,
                day=target_d.day,
                hour=0,
                minute=0,
                second=0,
                microsecond=0,
            )
            d_end = d_start + timedelta(days=1) - timedelta(seconds=1)
            base_label = target_d.isoformat()
            narrowed = _narrow_day_with_clock(d_start, d_end, base_label)
            if narrowed is not None:
                return narrowed
            return TemporalWindow(
                label=base_label,
                start_utc=to_utc_iso(d_start),
                end_utc=to_utc_iso(d_end),
                is_explicit=True,
            )

        start_local = local_now - timedelta(days=self._ret_cfg.default_lookback_days)
        return TemporalWindow(
            label=raw_expr,
            start_utc=to_utc_iso(start_local),
            end_utc=to_utc_iso(utc_now),
            is_explicit=False,
        )

    async def resolve_or_create_episode_id(
        self,
        vault: OnixVault,
        ref_utc: datetime | None = None,
    ) -> str:
        utc_now = (ref_utc or datetime.now(UTC)).astimezone(UTC)
        local_now = utc_now.astimezone(self._tz)
        now_iso = to_utc_iso(utc_now)
        gap_cutoff = to_utc_iso(
            utc_now - timedelta(minutes=self._mem_cfg.episode_gap_minutes)
        )
        local_date = local_now.date().isoformat()
        vault_bucket = _to_vault_time_bucket(classify_time_bucket(local_now))

        async with vault.write_transaction() as conn:
            cur = await conn.execute(
                """
                SELECT episode_id, ended_at_utc
                FROM episodes
                WHERE ended_at_utc >= ?
                ORDER BY ended_at_utc DESC
                LIMIT 1;
                """,
                (gap_cutoff,),
            )
            row = await cur.fetchone()
            if row is not None:
                ep_id = str(row["episode_id"])
                await conn.execute(
                    "UPDATE episodes SET ended_at_utc = ? WHERE episode_id = ?;",
                    (now_iso, ep_id),
                )
                return ep_id

            ep_id = f"ep_{uuid.uuid4().hex[:12]}"
            await conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, started_at_utc, ended_at_utc, local_date, time_bucket, turn_count
                )
                VALUES (?, ?, ?, ?, ?, 0);
                """,
                (ep_id, now_iso, now_iso, local_date, vault_bucket),
            )
            return ep_id
