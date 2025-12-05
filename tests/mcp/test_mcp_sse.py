"""Integration tests for MCP 2024-11-05 HTTP+SSE transport (/sse + /messages)."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI


@pytest.mark.anyio
async def test_mcp_2024_11_05_http_sse_session_and_tools(offline_app: FastAPI) -> None:
    transport = httpx.ASGITransport(app=offline_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://citeright.test") as client:
        r_sse = await client.get(
            "/sse",
            headers={"X-CiteRight-Tenant": "tenant_a", "X-CiteRight-Groups": "tenant_a:compliance"},
        )
        assert r_sse.status_code == 200
        assert "/messages?session_id=" in r_sse.text
        session_id = r_sse.text.split("session_id=", 1)[1].splitlines()[0].strip()

        r_init = await client.post(
            f"/messages?session_id={session_id}",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        assert r_init.status_code == 200
        assert r_init.json()["result"]["protocolVersion"] == "2024-11-05"

        r_call = await client.post(
            f"/messages?session_id={session_id}",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "search_circulars",
                    "arguments": {"query": "V-CIP retention clause 18.b", "as_of": "2024-06-01"},
                },
            },
        )
        assert r_call.status_code == 200
        payload = json.loads(r_call.json()["result"]["content"][0]["text"])
        assert payload["results"][0]["clause_id"] == "rbi-md-dor-kyc-2023-05-04#18.b"
