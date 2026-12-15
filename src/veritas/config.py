"""Centralised, environment-driven configuration (pydantic-settings).

Every setting can be overridden with an environment variable prefixed with
``VERITAS_`` (for example ``VERITAS_LLM_MODEL``) or via a ``.env`` file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from veritas.errors import ConfigError

#: SEC fair-access policy caps automated traffic at 10 requests per second.
SEC_MAX_RPS = 10.0


class Settings(BaseSettings):
    """Runtime settings for Veritas."""

    model_config = SettingsConfigDict(
        env_prefix="VERITAS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- storage -----------------------------------------------------------------
    data_dir: Path = Field(default=Path("data"), description="Root for index, filings and caches.")

    # --- SEC EDGAR -------------------------------------------------------------------
    sec_user_agent: str = Field(
        default="",
        description="Descriptive User-Agent required by SEC, e.g. 'Your Name you@example.com'.",
    )
    sec_max_requests_per_second: float = Field(default=5.0, gt=0, le=SEC_MAX_RPS)

    # --- LLM (any OpenAI-compatible endpoint) ----------------------------------------
    llm_provider: Literal["openai_compatible", "fake"] = "openai_compatible"
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_context_window: int = Field(default=32_768, gt=0)
    llm_timeout_s: float = Field(default=60.0, gt=0)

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
    agent_max_evidence: int = Field(default=15, gt=0)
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
        """Return the SEC User-Agent or fail with an actionable message."""
        ua = self.sec_user_agent.strip()
        if not ua or "@" not in ua:
            raise ConfigError(
                "SEC requires a descriptive User-Agent with a contact email. "
                "Set VERITAS_SEC_USER_AGENT='Your Name your.email@example.com'."
            )
        return ua
