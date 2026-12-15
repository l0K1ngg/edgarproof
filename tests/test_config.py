from __future__ import annotations

import pytest
from pydantic import ValidationError

from veritas.config import Settings
from veritas.errors import ConfigError


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERITAS_LLM_MODEL", "qwen-plus")
    monkeypatch.setenv("VERITAS_LLM_API_KEY", "sk-secret")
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
