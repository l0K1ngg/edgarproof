"""Durable checkpoints (SQLite) so interrupted runs can be resumed later."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


def sqlite_checkpointer(path: Path) -> SqliteSaver:
    """Open (and create) a SQLite checkpoint store; close it with ``saver.conn.close()``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


@contextmanager
def open_checkpointer(path: Path) -> Iterator[SqliteSaver]:
    """Context-managed :func:`sqlite_checkpointer` that always closes the connection."""
    saver = sqlite_checkpointer(path)
    try:
        yield saver
    finally:
        saver.conn.close()
