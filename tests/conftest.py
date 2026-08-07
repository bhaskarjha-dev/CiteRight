"""Shared pytest fixtures for offline API, MCP OAuth 2.1 RS, and RLS tests."""

from __future__ import annotations

import pytest
from fastapi import FastAPI

from citeright.api.app import create_app
from citeright.auth.oauth import OAuth21Verifier
from citeright.config import Settings
from citeright.ingest.fixtures import write_c1_fixtures
from citeright.testing_oidc import EphemeralOIDCIssuer


@pytest.fixture(scope="session")
def oidc_issuer() -> EphemeralOIDCIssuer:
    return EphemeralOIDCIssuer()


@pytest.fixture(scope="session")
def verifier(oidc_issuer: EphemeralOIDCIssuer) -> OAuth21Verifier:
    return OAuth21Verifier(
        expected_issuer=oidc_issuer.issuer,
        expected_audience=oidc_issuer.audience,
        jwks=oidc_issuer.jwks(),
    )


@pytest.fixture()
def offline_app(oidc_issuer: EphemeralOIDCIssuer, verifier: OAuth21Verifier) -> FastAPI:
    write_c1_fixtures()
    cfg = Settings(
        oauth_issuer=oidc_issuer.issuer,
        oauth_audience=oidc_issuer.audience,
        oauth_protected_resource_url=oidc_issuer.audience,
    )
    return create_app(settings=cfg, verifier=verifier, offline_mode=True)
