"""Exception hierarchy for EdgarProof."""

from __future__ import annotations


class EdgarProofError(Exception):
    """Base class for all EdgarProof errors."""


class ConfigError(EdgarProofError):
    """Raised when required configuration is missing or invalid."""


class EdgarError(EdgarProofError):
    """Raised when SEC EDGAR returns an unexpected response."""


class IndexMismatchError(EdgarProofError):
    """Raised when a persisted index was built with a different embedding model."""


class UnknownThreadError(EdgarProofError):
    """Raised when resuming or reading a run that has no saved checkpoint."""


class RunNotPausedError(EdgarProofError):
    """Raised when resuming a run that is not waiting for human review."""


class LLMTimeoutError(EdgarProofError):
    """An LLM call exceeded its hard wall-clock limit on every attempt."""
