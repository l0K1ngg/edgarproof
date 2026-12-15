from __future__ import annotations

import pytest
from pydantic import ValidationError

from edgarproof.config import Settings
from edgarproof.errors import ConfigError


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGARPROOF_LLM_MODEL", "qwen-plus")
    monkeypatch.setenv("EDGARPROOF_LLM_API_KEY", "sk-secret")
    s = Settings()
    assert s.llm_model == "qwen-plus"
    assert s.llm_api_key is not None
    assert "sk-secret" not in repr(s)


def test_sec_rate_limit_is_capped() -> None:
    with pytest.raises(ValidationError):
        Settings(sec_max_requests_per_second=11)


@pytest.mark.parametrize("ua", ["", "   ", "no-email-here"])
def test_user_agent_required(ua: str) -> None:
    with pytest.raises(ConfigError):
        Settings(sec_user_agent=ua).require_sec_user_agent()


def test_embed_id_distinguishes_models() -> None:
    assert Settings(embed_provider="hash").embed_id == "hash:256"
    assert Settings().embed_id == "fastembed:BAAI/bge-small-en-v1.5"


def test_legacy_veritas_env_prefix_is_read_with_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERITAS_RRF_K", "7")
    monkeypatch.setenv("VERITAS_CHUNK_SIZE", "256")
    monkeypatch.setenv("EDGARPROOF_CHUNK_SIZE", "300")
    with pytest.warns(FutureWarning, match="VERITAS_RRF_K"):
        settings = Settings(_env_file=None)
    assert settings.rrf_k == 7
    assert settings.chunk_size == 300  # the new prefix wins


def test_sec_user_agent_is_required_and_placeholders_are_rejected() -> None:
    for bad in ("", "just a name", "Your Name you@example.com", "<your name> <x@y.org>"):
        with pytest.raises(ConfigError, match="EDGARPROOF_SEC_USER_AGENT"):
            Settings(sec_user_agent=bad).require_sec_user_agent()
    assert Settings(sec_user_agent="Jane Doe jane@lab.org").require_sec_user_agent() == (
        "Jane Doe jane@lab.org"
    )
