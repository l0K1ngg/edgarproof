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
