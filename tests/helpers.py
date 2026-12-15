"""Test helpers shared across modules."""

from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from edgarproof.agent.checkpoint import sqlite_checkpointer

_OPEN: list[SqliteSaver] = []


def checkpointer(path: Path) -> SqliteSaver:
    """A SQLite checkpointer that the autouse fixture in conftest closes after each test."""
    saver = sqlite_checkpointer(path)
    _OPEN.append(saver)
    return saver


def close_checkpointers() -> None:
    while _OPEN:
        _OPEN.pop().conn.close()
