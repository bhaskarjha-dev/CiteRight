"""OAuth 2.1 Resource Server (RFC 9728, 8707, 9207) and platform assertion verifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx
import jwt
from jwt.algorithms import ECAlgorithm, RSAAlgorithm
from mcp.server.auth.provider import AccessToken


class AuthError(Exception):
    """Raised when bearer token or platform assertion fails verification."""

    def __init__(self, code: str, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class Principal:
    """Verified caller identity and PostgreSQL RLS tenant binding."""

    sub: str
    iss: str
    aud: str
    tenant_id: str
    acl_groups: tuple[str, ...]
    scopes: tuple[str, ...]


def build_protected_resource_metadata(
    *,
    resource_url: str,
    issuer_url: str,
    scopes_supported: list[str] | None = None,
) -> dict[str, Any]:
    """Build RFC 9728 OAuth 2.0 Protected Resource Metadata payload."""
    return {
        "resource": resource_url,
        "authorization_servers": [issuer_url],
        "bearer_methods_supported": ["header"],
        "scopes_supported": scopes_supported or ["citeright:read"],
        "resource_name": "CiteRight Regulatory Retrieval MCP Server",
    }


class OAuth21Verifier:
    """Stateless OAuth 2.1 RS + IAP/ALB verifier checking aud and iss explicitly."""

    def __init__(
        self,
        *,
        auth_mode: str = "oidc",
        expected_issuer: str = "https://auth.citeright.local",
        expected_audience: str = "https://api.citeright.local/mcp",
        jwks: dict[str, Any] | None = None,
        jwks_url: str | None = None,
        principal_directory: dict[tuple[str, str], tuple[str, tuple[str, ...]]] | None = None,
        expected_alb_arn: str | None = None,
    ) -> None:
        self._auth_mode = auth_mode
        self._expected_issuer = expected_issuer
        self._expected_audience = expected_audience
        self._jwks = jwks
        self._jwks_url = jwks_url
        self._principal_directory = principal_directory or {}
        self._expected_alb_arn = expected_alb_arn

    def _resolve_key(self, unverified_header: dict[str, Any]) -> Any:
        jwks_data = self._jwks
        if jwks_data is None and self._jwks_url:
            if self._jwks_url.startswith("{"):
                jwks_data = json.loads(self._jwks_url)
            elif self._jwks_url.startswith("http://") or self._jwks_url.startswith("https://"):
                resp = httpx.get(self._jwks_url, timeout=5.0)
                resp.raise_for_status()
                jwks_data = resp.json()
            else:
                from pathlib import Path

                jwks_data = json.loads(Path(self._jwks_url).read_text(encoding="utf-8"))

        if not jwks_data or "keys" not in jwks_data:
            raise AuthError("invalid_token", "No verification JWKS configured")

        kid = unverified_header.get("kid")
        for jwk in jwks_data["keys"]:
            if kid and jwk.get("kid") != kid:
                continue
            kty = jwk.get("kty")
            if kty == "RSA":
                return RSAAlgorithm.from_jwk(json.dumps(jwk))
            if kty == "EC":
                return ECAlgorithm.from_jwk(json.dumps(jwk))
        raise AuthError("invalid_token", "Matching signing key not found in JWKS")

    def _decode_jwt(self, token: str, *, expected_issuer: str | None = None) -> dict[str, Any]:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise AuthError("invalid_token", f"Malformed JWT header: {exc}") from exc

        key = self._resolve_key(header)
        iss = expected_issuer or self._expected_issuer
        try:
            claims = jwt.decode(
                token,
                key=key,
                algorithms=["RS256", "ES256"],
                audience=self._expected_audience,
                issuer=iss,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except jwt.InvalidAudienceError as exc:
            raise AuthError("invalid_audience", "Token audience mismatch (RFC 8707)") from exc
        except jwt.InvalidIssuerError as exc:
            raise AuthError("invalid_issuer", "Token issuer mismatch (RFC 9207)") from exc
        except jwt.PyJWTError as exc:
            raise AuthError("invalid_token", f"Token verification failed: {exc}") from exc
        return dict(claims)

    def _principal_from_claims(self, claims: dict[str, Any]) -> Principal:
        iss = str(claims["iss"])
        sub = str(claims["sub"])
        aud_raw = claims["aud"]
        aud = str(aud_raw[0]) if isinstance(aud_raw, list) else str(aud_raw)

        # Look up mapped principal directory first; fall back to verified token claims.
        mapped = self._principal_directory.get((iss, sub))
        if mapped is not None:
            tenant_id, acl_groups = mapped
        else:
            tenant_raw = claims.get("tenant_id")
            if not isinstance(tenant_raw, str) or not tenant_raw:
                raise AuthError("insufficient_claims", "Verified token lacks tenant_id binding", 403)
            tenant_id = tenant_raw
            groups_raw = claims.get("acl_groups") or claims.get("groups") or []
            if not isinstance(groups_raw, list) or not groups_raw:
                raise AuthError("insufficient_claims", "Verified token lacks acl_groups", 403)
            acl_groups = tuple(str(g) for g in groups_raw)

        scope_val = claims.get("scope", "")
        scopes = tuple(s for s in str(scope_val).split() if s) if scope_val else ("citeright:read",)
        return Principal(
            sub=sub,
            iss=iss,
            aud=aud,
            tenant_id=tenant_id,
            acl_groups=acl_groups,
            scopes=scopes,
        )

    def verify_headers(self, headers: dict[str, str]) -> Principal:
        """Verify incoming HTTP request headers according to configured auth_mode."""
        lowered = {k.lower(): v for k, v in headers.items()}

        if self._auth_mode == "iap":
            iap_token = lowered.get("x-goog-iap-jwt-assertion")
            if not iap_token:
                raise AuthError("missing_token", "Missing X-Goog-IAP-JWT-Assertion header")
            claims = self._decode_jwt(iap_token, expected_issuer="https://cloud.google.com/iap")
            return self._principal_from_claims(claims)

        if self._auth_mode == "alb":
            alb_token = lowered.get("x-amzn-oidc-data")
            if not alb_token:
                raise AuthError("missing_token", "Missing X-Amzn-Oidc-Data header")
            try:
                header = jwt.get_unverified_header(alb_token)
            except jwt.PyJWTError as exc:
                raise AuthError("invalid_token", f"Malformed ALB OIDC header: {exc}") from exc
            if header.get("alg") != "ES256":
                raise AuthError("invalid_token", "ALB OIDC assertion must use ES256")
            if self._expected_alb_arn and header.get("signer") != self._expected_alb_arn:
                raise AuthError("invalid_signer", "ALB signer ARN mismatch")
            claims = self._decode_jwt(alb_token)
            return self._principal_from_claims(claims)

        auth_header = lowered.get("authorization", "")
        if not auth_header.startswith("Bearer "):
            raise AuthError("missing_token", "Bearer token required")
        token = auth_header[len("Bearer ") :].strip()
        if not token:
            raise AuthError("missing_token", "Empty bearer token")
        claims = self._decode_jwt(token)
        return self._principal_from_claims(claims)

    async def verify_token(self, token: str) -> AccessToken | None:
        """Implement mcp.server.auth.provider.TokenVerifier for stateless /mcp RS."""
        try:
            claims = self._decode_jwt(token)
            principal = self._principal_from_claims(claims)
        except AuthError:
            return None
        return AccessToken(
            token=token,
            client_id=principal.sub,
            scopes=list(principal.scopes),
            expires_at=int(claims["exp"]),
            resource=self._expected_audience,
            subject=principal.sub,
            claims={
                "iss": principal.iss,
                "aud": principal.aud,
                "tenant_id": principal.tenant_id,
                "acl_groups": list(principal.acl_groups),
            },
        )
