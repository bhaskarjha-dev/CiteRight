"""Tenant principal context resolved from gateway headers prior to OAuth 2.1 RS migration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Principal:
    sub: str
    iss: str
    aud: str
    tenant_id: str
    acl_groups: tuple[str, ...]
    scopes: tuple[str, ...]
