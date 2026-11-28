"""Stateless MCP server (2026-07-28 Streamable HTTP, OAuth 2.1 RS, strictly 2 tools)."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from pydantic import AnyHttpUrl

from citeright.api.schemas import PassageResponse, SearchRequest, SearchResponse
from citeright.auth.oauth import OAuth21Verifier, Principal

if TYPE_CHECKING:
    from citeright.rag.service import CiteRightService


class PassageNotFoundError(LookupError):
    """Uniform error returned for both nonexistent and unauthorized passages."""


def _principal_from_mcp_context() -> Principal:
    token = get_access_token()
    if token is None or not token.claims:
        raise PermissionError("OAuth 2.1 bearer token with tenant claims required")
    claims = token.claims
    return Principal(
        sub=str(token.subject or token.client_id),
        iss=str(claims.get("iss", "")),
        aud=str(token.resource or claims.get("aud", "")),
        tenant_id=str(claims["tenant_id"]),
        acl_groups=tuple(str(g) for g in claims.get("acl_groups", ())),
        scopes=tuple(token.scopes),
    )


def create_mcp_server(
    *,
    service: CiteRightService,
    verifier: OAuth21Verifier,
    issuer_url: str,
    resource_server_url: str,
) -> MCPServer:
    """Create stateless MCPServer exposing strictly search_circulars and get_passage."""
    server = MCPServer(
        name="CiteRight",
        title="CiteRight Regulatory Search MCP Server",
        instructions=("Read-only OAuth 2.1 protected regulatory retrieval server for RBI and SEBI circulars."),
        version="0.1.0",
        token_verifier=verifier,
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(issuer_url),
            resource_server_url=AnyHttpUrl(resource_server_url),
            validate_token_resource=True,
            required_scopes=["citeright:read"],
        ),
    )

    @server.tool()
    async def search_circulars(
        query: str,
        top_k: int = 5,
        as_of: date | None = None,
        snapshot_tag: str | None = None,
        applies_to: str | None = None,
    ) -> dict[str, Any]:
        """Search RBI Master Directions and SEBI link-only metadata as of a date."""
        principal = _principal_from_mcp_context()
        req = SearchRequest(
            query=query,
            top_k=top_k,
            as_of=as_of,
            snapshot_tag=snapshot_tag,
            applies_to=applies_to,
        )
        resp: SearchResponse = await service.search(principal, req)
        return resp.model_dump(mode="json")

    @server.tool()
    async def get_passage(
        passage_id: str,
        as_of: date | None = None,
        snapshot_tag: str | None = None,
    ) -> dict[str, Any]:
        """Fetch an authorized regulatory passage and its supersession lineage by ID.

        Returns identical `not_found` for both nonexistent and unauthorized passages.
        """
        principal = _principal_from_mcp_context()
        passage: PassageResponse | None = await service.get_passage(
            principal,
            passage_id,
            as_of=as_of,
            snapshot_tag=snapshot_tag,
        )
        if passage is None:
            return {
                "error": "not_found",
                "message": "Requested passage was not found.",
                "passage_id": passage_id,
            }
        return passage.model_dump(mode="json")

    return server
