"""FastAPI service package exposing the C3 HTTP/SSE retrieval and answer API."""

from citeright.api.app import create_app

__all__ = ["create_app"]
