"""Exception hierarchy for Veritas."""

from __future__ import annotations


class VeritasError(Exception):
    """Base class for all Veritas errors."""


class ConfigError(VeritasError):
    """Raised when required configuration is missing or invalid."""


class EdgarError(VeritasError):
    """Raised when SEC EDGAR returns an unexpected response."""


class IndexMismatchError(VeritasError):
    """Raised when a persisted index was built with a different embedding model."""


class UnknownThreadError(VeritasError):
    """Raised when resuming or reading a run that has no saved checkpoint."""


class RunNotPausedError(VeritasError):
    """Raised when resuming a run that is not waiting for human review."""
