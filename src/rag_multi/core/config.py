"""
Purpose:        Single, typed source of truth for all runtime configuration.
Responsibilities:
    - Load non-secret settings from configs/default.yaml with env-var overrides.
    - Load .env into the process environment so provider SDKs and key-presence
      checks see GROQ_API_KEY / GOOGLE_API_KEY.
    - Keep *secrets* out of the settings object — they are read from the
      environment at the point of use (see core.llm / core.embeddings).
Dependencies:   pydantic, pydantic-settings, pyyaml, python-dotenv.
Future extensions: per-environment config files (dev/prod), secret managers,
    a `profiles` layer selecting Chroma vs Qdrant / DuckDB vs Postgres.

Override precedence (highest first): constructor args > environment (prefix
`RAG_MULTI_`, nested via `__`) > .env > configs/default.yaml > field defaults.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

# src/rag_multi/core/config.py -> project root is three parents up from this file's dir.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "default.yaml"
ENV_PATH: Path = PROJECT_ROOT / ".env"

# Load .env once at import so os.getenv sees the keys (SDKs read them directly).
load_dotenv(ENV_PATH, override=False)


class AppSettings(BaseModel):
    name: str = "rag_multi"
    log_level: str = "INFO"


class LLMSettings(BaseModel):
    """Groq chat model for agent reasoning / tool calling (text). Groq has no vision
    model available on this account, so document vision runs on Gemini (see VisionSettings)."""

    provider: Literal["groq"] = "groq"
    model: str = "openai/gpt-oss-120b"
    temperature: float = 0.0
    max_tokens: int = 2048


class VisionSettings(BaseModel):
    """Multimodal model for reading document images. Gemini is natively multimodal;
    Groq exposes no vision model, so this is Gemini-only by necessity."""

    provider: Literal["google"] = "google"
    model: str = "gemini-2.5-flash"
    temperature: float = 0.0


class EmbeddingSettings(BaseModel):
    """Embeddings run on Gemini — Groq exposes no embeddings API. `fake` yields a
    deterministic offline embedder for hermetic tests."""

    provider: Literal["google", "fake", "local"] = "google"
    model: str = "gemini-embedding-001"
    local_model: str = "sentence-transformers/all-MiniLM-L6-v2"   # used when provider == "local"


class ResilienceSettings(BaseModel):
    groq_rpm: int = 30          # client-side request/min cap for Groq
    gemini_embed_rpd: int = 1000  # daily-cap guard for the Gemini embedding path


class _YamlConfigSource(PydanticBaseSettingsSource):
    """Settings source that supplies defaults from configs/default.yaml.

    Placed *below* the env source so environment variables win over the file.
    """

    def __init__(self, settings_cls: type[BaseSettings], path: Path) -> None:
        super().__init__(settings_cls)
        self._data: dict[str, Any] = {}
        if path.is_file():
            self._data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        # Whole payload is provided via __call__; per-field lookup is unused.
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return self._data


class Settings(BaseSettings):
    """Typed, immutable-ish application settings. Construct via `get_settings()`."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_MULTI_",
        env_nested_delimiter="__",
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app: AppSettings = Field(default_factory=AppSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    vision: VisionSettings = Field(default_factory=VisionSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    resilience: ResilienceSettings = Field(default_factory=ResilienceSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_source = _YamlConfigSource(settings_cls, DEFAULT_CONFIG_PATH)
        # Priority high -> low.
        return (init_settings, env_settings, dotenv_settings, yaml_source, file_secret_settings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton (cached)."""
    return Settings()
