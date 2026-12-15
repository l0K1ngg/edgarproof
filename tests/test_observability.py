"""Optional tracing hook configuration."""

from __future__ import annotations

import pytest

from edgarproof.config import Settings
from edgarproof.errors import ConfigError
from edgarproof.observability import tracing_callbacks


def test_tracing_is_off_by_default() -> None:
    assert tracing_callbacks(Settings(_env_file=None)) == []


def test_langfuse_requires_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with pytest.raises(ConfigError, match="LANGFUSE_PUBLIC_KEY"):
        tracing_callbacks(Settings(_env_file=None, langfuse_enabled=True))


def test_langfuse_handler_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langfuse")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_HOST", "http://127.0.0.1:9")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")  # never export from tests
    (handler,) = tracing_callbacks(Settings(_env_file=None, langfuse_enabled=True))
    assert type(handler).__name__.endswith("CallbackHandler")
