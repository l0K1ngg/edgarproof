"""Optional tracing hooks (off by default).

Cost, latency and LLM-call accounting is always on and returned in
:class:`edgarproof.agent.result.RunStats`. External tracing is opt-in:

* **Langfuse**: ``pip install 'edgarproof[langfuse]'``, then set
  ``EDGARPROOF_LANGFUSE_ENABLED=true``
  plus Langfuse's own ``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY`` and ``LANGFUSE_HOST``.
  Each graph run becomes a trace with one span per node (LangChain callback protocol).
"""

from __future__ import annotations

import os
from typing import Any

from edgarproof.config import Settings
from edgarproof.errors import ConfigError

LANGFUSE_ENV = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


def tracing_callbacks(settings: Settings) -> list[Any]:
    """LangChain callback handlers to attach to every graph run."""
    if not settings.langfuse_enabled:
        return []
    missing = [k for k in LANGFUSE_ENV if not os.environ.get(k)]
    if missing:
        raise ConfigError(
            f"EDGARPROOF_LANGFUSE_ENABLED is set but {', '.join(missing)} is missing."
        )
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise ConfigError(
            f"Langfuse tracing needs the optional extra: pip install 'edgarproof[langfuse]' ({exc})"
        ) from exc
    return [CallbackHandler()]
