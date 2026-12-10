from __future__ import annotations

from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseModel):
    host: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    default_think: bool = False
    temperature: float = Field(0.4, ge=0.0, le=2.0)
    max_history_turns: int = Field(20, ge=2, le=100)
    timeout_seconds: float = Field(60.0, gt=0.0)


class VoiceConfig(BaseModel):
    enabled: bool = True
    model_path: Path
    config_path: Path | None = None
    speaker_id: int | None = None
    length_scale: float = Field(1.0, gt=0.1, le=3.0)
    noise_scale: float = Field(0.667, ge=0.0, le=2.0)
    noise_w: float = Field(0.8, ge=0.0, le=2.0)
    sentence_silence: float = Field(0.15, ge=0.0, le=2.0)
    audio_blocksize: int = Field(2048, ge=256, le=16384)

    @model_validator(mode="after")
    def validate_voice_artifacts(self) -> VoiceConfig:
        if not self.enabled:
            return self
        resolved_model = self.model_path.expanduser().resolve()
        if not resolved_model.is_file():
            raise ValueError(f"Piper ONNX model not found at: {resolved_model}")
        self.model_path = resolved_model

        resolved_cfg = (
            self.config_path.expanduser().resolve()
            if self.config_path is not None
            else Path(f"{resolved_model}.json")
        )
        if not resolved_cfg.is_file():
            raise ValueError(f"Piper voice config JSON not found at: {resolved_cfg}")
        self.config_path = resolved_cfg
        return self


class MemoryConfig(BaseModel):
    db_path: Path = Field(default=Path("data/onix_vault.db"))
    busy_timeout_ms: int = Field(5000, ge=500, le=60000)
    embedding_model: str = Field("BAAI/bge-small-en-v1.5", min_length=1)
    embedding_dim: int = Field(384, ge=64, le=4096)
    embedding_cache_dir: Path = Field(default=Path("data/models/embeddings"))
    episode_gap_minutes: int = Field(30, ge=5, le=240)
    timezone: str = Field("Asia/Kolkata", min_length=1)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Invalid IANA timezone: {value}") from exc
        return value

    @model_validator(mode="after")
    def resolve_paths(self) -> MemoryConfig:
        self.db_path = self.db_path.expanduser().resolve()
        self.embedding_cache_dir = self.embedding_cache_dir.expanduser().resolve()
        return self


class RetrievalConfig(BaseModel):
    rrf_k: int = Field(60, ge=1, le=500)
    candidate_limit: int = Field(25, ge=5, le=200)
    top_k_episodes: int = Field(5, ge=1, le=25)
    min_cosine_similarity: float = Field(0.62, ge=0.0, le=1.0)
    ring2_recent_days: int = Field(14, ge=3, le=60)
    ring2_min_cosine_similarity: float = Field(0.64, ge=0.0, le=1.0)
    ring3_archive_min_cosine_similarity: float = Field(0.70, ge=0.0, le=1.0)
    late_night_cutoff_hour: int = Field(5, ge=1, le=8)
    waking_session_lookback_hours: int = Field(8, ge=2, le=16)
    couple_days_min: int = Field(2, ge=1, le=7)
    couple_days_max: int = Field(4, ge=2, le=14)
    last_week_min: int = Field(5, ge=3, le=14)
    last_week_max: int = Field(10, ge=5, le=21)
    recently_days: int = Field(14, ge=3, le=60)
    recency_weight: float = Field(0.008, ge=0.0, le=0.1)
    recency_half_life_days: float = Field(14.0, gt=0.5, le=365.0)

    @model_validator(mode="after")
    def validate_ranges(self) -> RetrievalConfig:
        if self.couple_days_min > self.couple_days_max:
            raise ValueError("couple_days_min cannot exceed couple_days_max")
        if self.last_week_min > self.last_week_max:
            raise ValueError("last_week_min cannot exceed last_week_max")
        if not (
            self.min_cosine_similarity
            <= self.ring2_min_cosine_similarity
            <= self.ring3_archive_min_cosine_similarity
        ):
            raise ValueError(
                "Cosine thresholds must increase monotonically across rings: "
                "min_cosine_similarity <= ring2_min_cosine_similarity <= ring3_archive_min_cosine_similarity"
            )
        return self


_DEFAULT_INTENT_ANCHORS: tuple[str, ...] = (
    "What did we talk about earlier?",
    "Do you remember what I told you?",
    "Have we ever discussed this topic before?",
    "What did we talk about this morning or evening?",
    "What did we discuss yesterday or last week?",
    "Check our conversation history.",
    "How many times did I mention this?",
    "Remind me to do something later.",
    "Set a reminder or deadline for me.",
    "What reminders or tasks do I have open?",
    "Mark my reminder or task as completed.",
    "You never gave me that command or answer.",
    "Did I ever tell you my preference or name?",
    "Summarize what we discussed today.",
    "When did we last talk about this?",
    "Add this to my reminders list.",
    "Cancel or complete my open task.",
    "Recall my previous message.",
)

class CognitiveConfig(BaseModel):
    max_parallel_batch_size: int = Field(4, ge=1, le=16)
    max_dag_waves: int = Field(5, ge=1, le=20)
    immediate_coref_window_turns: int = Field(4, ge=1, le=12)
    immediate_coref_max_minutes: int = Field(10, ge=1, le=30)
    guard_expiry_hours: int = Field(48, ge=1, le=720)
    clarification_expiry_minutes: int = Field(30, ge=1, le=1440)
    task_stack_expiry_hours: int = Field(72, ge=1, le=720)
    entity_fuzzy_threshold: float = Field(0.86, ge=0.5, le=1.0)
    default_honorific: str = Field("Sir", min_length=1)
    intent_similarity_threshold: float = Field(default=0.68, ge=0.0, le=1.0)
    intent_anchors: list[str] = Field(
        default_factory=lambda: list(_DEFAULT_INTENT_ANCHORS)
    )


class OnixSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ONIX_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    llm: LLMConfig
    voice: VoiceConfig
    memory: MemoryConfig
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    cognitive: CognitiveConfig = Field(default_factory=CognitiveConfig)

    @classmethod
    def load(cls, yaml_path: Path = Path("config/settings.yaml")) -> OnixSettings:
        if not yaml_path.is_file():
            raise FileNotFoundError(
                f"Configuration file missing: {yaml_path.resolve()}"
            )
        with yaml_path.open("r", encoding="utf-8") as handle:
            raw_data: dict[str, Any] = yaml.safe_load(handle) or {}
        return cls(**raw_data)
