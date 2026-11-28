"""OAuth 2.1 RS (RFC 9728/8707/9207) and two-user stateless /mcp integration tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import jwt
import pytest
from fastapi import FastAPI

from citeright.testing_oidc import EphemeralOIDCIssuer


def _extract_mcp_result(resp: httpx.Response) -> dict[str, Any]:
    data = resp.json()
    if "result" in data and "structuredContent" in data["result"]:
        return dict(data["result"]["structuredContent"])
    if "result" in data and "content" in data["result"]:
        return json.loads(data["result"]["content"][0]["text"])
    return data


@pytest.mark.anyio
async def test_oauth21_aud_iss_enforcement_and_two_user_mcp(
    offline_app: FastAPI,
    oidc_issuer: EphemeralOIDCIssuer,
) -> None:
    tok_a = oidc_issuer.issue_token(
        sub="dutybound-user-a",
        tenant_id="tenant_a",
        acl_groups=["tenant_a:compliance", "tenant_a:risk"],
    )
    tok_b = oidc_issuer.issue_token(
        sub="dutybound-user-b",
        tenant_id="tenant_b",
        acl_groups=["tenant_b:compliance", "tenant_b:credit"],
    )
    wrong_aud = oidc_issuer.issue_token(
        sub="wrong-aud",
        tenant_id="tenant_a",
        acl_groups=["tenant_a:compliance"],
        audience="https://other-service.example/mcp",
    )
    wrong_iss = oidc_issuer.issue_token(
        sub="wrong-iss",
        tenant_id="tenant_a",
        acl_groups=["tenant_a:compliance"],
        issuer="https://rogue-idp.example",
    )
    expired_tok = jwt.encode(
        {
            "sub": "expired-user",
            "iss": oidc_issuer.issuer,
            "aud": oidc_issuer.audience,
            "tenant_id": "tenant_a",
            "acl_groups": ["tenant_a:compliance"],
            "exp": datetime.now(UTC) - timedelta(minutes=2),
        },
        oidc_issuer._private_key,  # noqa: SLF001
        algorithm="RS256",
        headers={"kid": oidc_issuer.kid},
    )

    transport = httpx.ASGITransport(app=offline_app)
    async with (
        offline_app.router.lifespan_context(offline_app),
        httpx.AsyncClient(transport=transport, base_url="http://citeright.test") as client,
    ):
        # 1. Protected resource metadata (RFC 9728)
        prm = await client.get("/.well-known/oauth-protected-resource")
        assert prm.status_code == 200
        assert prm.json()["authorization_servers"] == [oidc_issuer.issuer]

        # 2. Missing, wrong-audience, wrong-issuer, and expired tokens rejected on both HTTP & /mcp
        for bad_headers in (
            {},
            {"Authorization": f"Bearer {wrong_aud}"},
            {"Authorization": f"Bearer {wrong_iss}"},
            {"Authorization": f"Bearer {expired_tok}"},
        ):
            r_http = await client.post("/v1/search", headers=bad_headers, json={"query": "KYC"})
            assert r_http.status_code == 401
            r_mcp = await client.post(
                "/mcp",
                headers={**bad_headers, "Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            assert r_mcp.status_code == 401

        # 3. Strictly two read-only tools exposed over stateless Streamable HTTP /mcp
        mcp_hdr_a = {
            "Authorization": f"Bearer {tok_a}",
            "Accept": "application/json, text/event-stream",
        }
        r_list = await client.post(
            "/mcp",
            headers=mcp_hdr_a,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert r_list.status_code == 200
        assert "mcp-session-id" not in {k.lower() for k in r_list.headers}
        tool_names = {t["name"] for t in r_list.json()["result"]["tools"]}
        assert tool_names == {"search_circulars", "get_passage"}

        # 4. Two-user test + zero existence oracle on get_passage
        r_search_a = await client.post(
            "/mcp",
            headers=mcp_hdr_a,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "search_circulars",
                    "arguments": {"query": "V-CIP retention clause 18.b", "as_of": "2024-06-01"},
                },
            },
        )
        assert r_search_a.status_code == 200
        search_res = _extract_mcp_result(r_search_a)
        assert search_res["results"][0]["clause_id"] == "rbi-md-dor-kyc-2023-05-04#18.b"

        r_pass_a = await client.post(
            "/mcp",
            headers=mcp_hdr_a,
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "get_passage",
                    "arguments": {"passage_id": "syn-tenant-a-kyc-policy-2026-01-15#2.restricted"},
                },
            },
        )
        assert r_pass_a.status_code == 200
        assert "CANARY_KAVERI_7F3A" in _extract_mcp_result(r_pass_a)["text"]

        # User B requesting User A's passage vs nonexistent passage must return identical not_found
        mcp_hdr_b = {
            "Authorization": f"Bearer {tok_b}",
            "Accept": "application/json, text/event-stream",
        }
        r_unauth = await client.post(
            "/mcp",
            headers=mcp_hdr_b,
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "get_passage",
                    "arguments": {"passage_id": "syn-tenant-a-kyc-policy-2026-01-15#2.restricted"},
                },
            },
        )
        r_missing = await client.post(
            "/mcp",
            headers=mcp_hdr_b,
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "get_passage",
                    "arguments": {"passage_id": "nonexistent-doc#999"},
                },
            },
        )
        res_unauth = _extract_mcp_result(r_unauth)
        res_missing = _extract_mcp_result(r_missing)
        assert res_unauth["error"] == "not_found"
        assert res_missing["error"] == "not_found"
        assert res_unauth["message"] == res_missing["message"]

        # 5. Dutybound / MCP multi-user sequential tool workflow across 2 users (zero cross-user bleed)
        r_b_own = await client.post(
            "/mcp",
            headers=mcp_hdr_b,
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "search_circulars",
                    "arguments": {"query": "CANARY_VINDHYA_9C1D", "as_of": "2026-06-01"},
                },
            },
        )
        assert r_b_own.status_code == 200
        duty_res = _extract_mcp_result(r_b_own)
        assert duty_res["results"][0]["clause_id"] == "syn-tenant-b-lending-policy-2026-02-01#2.restricted"

        r_duty_pass = await client.post(
            "/mcp",
            headers=mcp_hdr_b,
            json={
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "get_passage",
                    "arguments": {"passage_id": duty_res["results"][0]["clause_id"]},
                },
            },
        )
        assert r_duty_pass.status_code == 200
        assert "CANARY_VINDHYA_9C1D" in _extract_mcp_result(r_duty_pass)["text"]

        r_a_retry = await client.post(
            "/mcp",
            headers=mcp_hdr_a,
            json={
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "search_circulars", "arguments": {"query": "CANARY_VINDHYA_9C1D"}},
            },
        )
        assert r_a_retry.status_code == 200
        assert "CANARY_VINDHYA_9C1D" not in r_a_retry.text
