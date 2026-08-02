"""OAuth 2.1 Resource Server verification and Principal resolution."""

from citeright.auth.oauth import (
    AuthError,
    OAuth21Verifier,
    Principal,
    build_protected_resource_metadata,
)

__all__ = [
    "AuthError",
    "OAuth21Verifier",
    "Principal",
    "build_protected_resource_metadata",
]
