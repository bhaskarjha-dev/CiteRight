"""FastAPI service package exposing the C3 HTTP/SSE retrieval and answer API."""

from __future__ import annotations

from typing import Any

__all__ = ["create_app"]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from citeright.api.app import create_app

        return create_app
    raise AttributeError(name)
