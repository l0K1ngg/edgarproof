"""HTTP API (FastAPI, the [serve] extra) and MCP server.

create_app is imported lazily so that the MCP server and the core package do not need
FastAPI installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from edgarproof.api.services import AppServices, ServicesHolder

if TYPE_CHECKING:
    from edgarproof.api.app import create_app

__all__ = ["AppServices", "ServicesHolder", "create_app"]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from edgarproof.api.app import create_app

        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
