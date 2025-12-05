"""Shared pytest fixtures for CiteRight offline integration tests."""

from __future__ import annotations

import pytest
from fastapi import FastAPI

from citeright.api.app import create_app
from citeright.config import Settings


@pytest.fixture()
def offline_app() -> FastAPI:
    return create_app(settings=Settings(), offline_mode=True)
