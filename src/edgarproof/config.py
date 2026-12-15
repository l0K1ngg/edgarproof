"""Centralised, environment-driven configuration (pydantic-settings).

Every setting can be overridden with an environment variable prefixed with
``EDGARPROOF_`` (for example ``EDGARPROOF_LLM_MODEL``) or via a ``.env`` file.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from edgarproof.errors import ConfigError

#: SEC fair-access policy caps automated traffic at 10 requests per second.
SEC_MAX_RPS = 10.0


#: Environment prefix used before the project was renamed (still read, with a warning).
LEGACY_ENV_PREFIX = "VERITAS_"


class _LegacyEnvSource(EnvSettingsSource):
    """Reads ``VERITAS_*`` variables at lower priority than ``EDGARPROOF_*`` ones."""

    def __call__(self) -> dict[str, Any]:
        data = super().__call__()
        if data:
            names = ", ".join(sorted(LEGACY_ENV_PREFIX + k.upper() for k in data))
            warnings.warn(
                f"{names}: the VERITAS_ prefix is deprecated, use EDGARPROOF_ instead",
                FutureWarning,
                stacklevel=2,
            )
        return data


class Settings(BaseSettings):
    """Runtime settings for EdgarProof."""

    model_config = SettingsConfigDict(
        env_prefix="EDGARPROOF_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        legacy = _LegacyEnvSource(settings_cls, env_prefix=LEGACY_ENV_PREFIX)
        return (init_settings, env_settings, legacy, dotenv_settings, file_secret_settings)

    # --- storage -----------------------------------------------------------------
    data_dir: Path = Field(default=Path("data"), description="Root for index, filings and caches.")

    # --- SEC EDGAR -------------------------------------------------------------------
    sec_user_agent: str = Field(
        default="",
        description="Required by the SEC: your name and a working email. No default.",
    )
    sec_max_requests_per_second: float = Field(default=5.0, gt=0, le=SEC_MAX_RPS)

    # --- LLM (any OpenAI-compatible endpoint) ----------------------------------------
    llm_provider: Literal["openai_compatible", "fake"] = "openai_compatible"
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_context_window: int = Field(default=32_768, gt=0)
    llm_timeout_s: float = Field(
        default=180.0,
        gt=0,
        description="Hard wall-clock limit for one LLM call (a local CPU model needs minutes).",
    )
    llm_max_retries: int = Field(
        default=2, ge=0, description="Retries after a failed or timed-out call."
    )
    llm_retry_backoff_s: float = Field(
        default=3.0, ge=0, description="First retry delay; doubles each time."
    )

    # --- embeddings / reranking --------------------------------------------------
    embed_provider: Literal["fastembed", "hash"] = "fastembed"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    hash_embed_dim: int = Field(default=256, gt=0)
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- chunking / retrieval ----------------------------------------------------
    chunk_size: int = Field(default=512, gt=32)
    chunk_overlap: int = Field(default=64, ge=0)
    table_mode: Literal["flat", "markdown"] = Field(
        default="flat", description="How 10-K data tables are rendered in the text."
    )
    vector_backend: Literal["auto", "lancedb", "simple"] = Field(
        default="auto",
        description="auto = the index's recorded backend, else lancedb if installed, else simple.",
    )
    retrieval_candidates: int = Field(default=30, gt=0)
    rrf_k: int = Field(default=60, gt=0)

    # --- agent ------------------------------------------------------------------------
    agent_max_attempts: int = Field(default=2, ge=0, description="Query-rewrite rounds.")
    agent_per_query_k: int = Field(default=5, gt=0)
    agent_max_evidence: int = Field(default=10, gt=0)
    agent_review_policy: Literal["never", "on_failure", "always"] = "on_failure"

    # --- observability ----------------------------------------------------------------
    llm_input_cost_per_mtok: float | None = Field(
        default=None, ge=0, description="USD per 1M prompt tokens (for cost accounting)."
    )
    llm_output_cost_per_mtok: float | None = Field(
        default=None, ge=0, description="USD per 1M completion tokens."
    )
    langfuse_enabled: bool = Field(
        default=False, description="Send graph traces to Langfuse (needs the 'langfuse' extra)."
    )

    # --- serving ----------------------------------------------------------------------
    api_key: SecretStr | None = Field(
        default=None, description="If set, the HTTP API requires 'Authorization: Bearer <key>'."
    )
    api_cors_origins: list[str] = Field(default_factory=list)
    api_max_question_chars: int = Field(default=2000, gt=0)
    api_rate_limit_per_minute: int = Field(
        default=120, ge=0, description="Requests per minute per API key / client IP (0 = off)."
    )
    api_reload_interval_s: float = Field(
        default=2.0, ge=0, description="How often API/MCP check for a re-ingested index (0 = off)."
    )

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def filings_dir(self) -> Path:
        return self.data_dir / "filings"

    @property
    def facts_path(self) -> Path:
        return self.data_dir / "facts.sqlite"

    @property
    def http_cache_dir(self) -> Path:
        return self.data_dir / "http_cache"

    @property
    def model_cache_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def embed_id(self) -> str:
        """Stable identifier of the embedding space, stored in the index manifest."""
        if self.embed_provider == "hash":
            return f"hash:{self.hash_embed_dim}"
        return f"{self.embed_provider}:{self.embed_model}"

    def require_sec_user_agent(self) -> str:
        """Return the SEC User-Agent or fail with an actionable message.

        SEC fair-access rules require every automated client to identify itself with a
        real contact, so there is deliberately no default and placeholders are rejected.
        """
        ua = self.sec_user_agent.strip()
        placeholder = any(d in ua.lower() for d in ("@example.", "you@", "your.email", "<"))
        if not ua or "@" not in ua or placeholder:
            raise ConfigError(
                "EDGARPROOF_SEC_USER_AGENT is not set to a real contact. The SEC requires a "
                "User-Agent that names you and gives a working email, and there is no default "
                "on purpose.\n"
                '  export EDGARPROOF_SEC_USER_AGENT="Jane Doe jane@your-domain.org"  '
                "(your own name and email)\n"
                "More: https://www.sec.gov/os/accessing-edgar-data"
            )
        return ua
