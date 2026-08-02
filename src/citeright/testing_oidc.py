"""Deterministic ephemeral RS256 OIDC issuer used for offline tests, demos, and two-user MCP checks."""

from __future__ import annotations

import json
import time
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa


class EphemeralOIDCIssuer:
    """In-memory RS256 OIDC token issuer generating valid RFC 8707/9207 test JWTs."""

    def __init__(
        self,
        *,
        issuer: str = "https://auth.citeright.local",
        audience: str = "http://citeright.test/mcp",
        kid: str = "citeright-test-key-1",
    ) -> None:
        self.issuer = issuer
        self.audience = audience
        self.kid = kid
        self._private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self._public_key = self._private_key.public_key()

    def jwks(self) -> dict[str, Any]:
        """Export public JWKS dictionary matching kid."""
        from jwt.algorithms import RSAAlgorithm

        jwk = json.loads(RSAAlgorithm.to_jwk(self._public_key))
        jwk["kid"] = self.kid
        jwk["use"] = "sig"
        jwk["alg"] = "RS256"
        return {"keys": [jwk]}

    def issue_token(
        self,
        *,
        sub: str,
        tenant_id: str,
        acl_groups: list[str],
        audience: str | None = None,
        issuer: str | None = None,
        scopes: str = "citeright:read",
        ttl_seconds: int = 3600,
    ) -> str:
        """Sign an RS256 OAuth 2.1 access token with tenant and ACL claims."""
        now = int(time.time())
        payload = {
            "iss": issuer or self.issuer,
            "sub": sub,
            "aud": audience or self.audience,
            "iat": now,
            "exp": now + ttl_seconds,
            "scope": scopes,
            "tenant_id": tenant_id,
            "acl_groups": acl_groups,
        }
        return jwt.encode(
            payload,
            self._private_key,
            algorithm="RS256",
            headers={"kid": self.kid},
        )
