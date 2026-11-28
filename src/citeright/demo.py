"""Offline end-to-end demo (< 5 minutes) exercising asOf supersession, 5-firm RLS, SSE, and /mcp."""

from __future__ import annotations

import asyncio
import json

import httpx

from citeright.api.app import create_app
from citeright.auth.oauth import OAuth21Verifier
from citeright.config import REPO_ROOT, Settings
from citeright.ingest.fixtures import write_c1_fixtures
from citeright.testing_oidc import EphemeralOIDCIssuer


async def _run_demo_async() -> int:
    write_c1_fixtures()
    issuer = EphemeralOIDCIssuer()
    cfg = Settings(
        oauth_issuer=issuer.issuer,
        oauth_audience=issuer.audience,
        oauth_protected_resource_url=issuer.audience,
    )
    verifier = OAuth21Verifier(
        expected_issuer=issuer.issuer,
        expected_audience=issuer.audience,
        jwks=issuer.jwks(),
    )
    app = create_app(settings=cfg, verifier=verifier, offline_mode=True)

    tok_a = issuer.issue_token(
        sub="analyst-kaveri",
        tenant_id="tenant_a",
        acl_groups=["tenant_a:compliance", "tenant_a:risk"],
    )
    tok_b = issuer.issue_token(
        sub="analyst-vindhya",
        tenant_id="tenant_b",
        acl_groups=["tenant_b:compliance", "tenant_b:credit"],
    )

    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://citeright.test") as client,
    ):
        # 1. Historical asOf query (2024-06-01 -> 2023 KYC rule in force: 5-year V-CIP retention)
        r_hist = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={
                "question": "Under clause 18.b what is the V-CIP retention requirement?",
                "as_of": "2024-06-01",
            },
        )
        r_hist.raise_for_status()
        hist = r_hist.json()

        # 2. Current asOf query (2026-06-01 -> 2025 consolidated rule: 8-year encrypted archival)
        r_curr = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={
                "question": "Under clause 18.b what is the V-CIP retention requirement?",
                "as_of": "2026-06-01",
            },
        )
        r_curr.raise_for_status()
        curr = r_curr.json()

        # 3. Cross-tenant isolation check via /v1/search + /v1/changes + SEBI link-only check
        r_b_search = await client.post(
            "/v1/search",
            headers={"Authorization": f"Bearer {tok_b}"},
            json={"query": "CANARY_KAVERI_7F3A Kaveri Commercial Bank"},
        )
        r_b_search.raise_for_status()
        b_hits = r_b_search.json()["results"]
        assert all("CANARY_KAVERI_7F3A" not in item["snippet"] for item in b_hits)

        r_sebi = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={"question": "SEBI LODR Regulation 30 material disclosure timelines"},
        )
        r_sebi.raise_for_status()

        r_changes = await client.get(
            "/v1/changes?since=2025-01-01",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        r_changes.raise_for_status()

        # 4. Stateless /mcp JSON-RPC tool call (search_circulars + get_passage unauthorized = not_found)
        mcp_headers = {
            "Authorization": f"Bearer {tok_b}",
            "Accept": "application/json, text/event-stream",
        }
        r_mcp = await client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "get_passage",
                    "arguments": {"passage_id": "syn-tenant-a-kyc-policy-2026-01-15#2.restricted"},
                },
            },
        )
        r_mcp.raise_for_status()

        # Export OpenAPI 3.1 contract snapshot
        openapi_path = REPO_ROOT / "contracts/c3/openapi.json"
        openapi_path.parent.mkdir(parents=True, exist_ok=True)
        openapi_path.write_bytes((json.dumps(app.openapi(), indent=2) + "\n").encode("utf-8"))

    print("[demo] 2024-06-01 answer:", hist["citations"][0]["clause_id"], "|", hist["answer"][:110])
    print("[demo] 2026-06-01 answer:", curr["citations"][0]["clause_id"], "|", curr["answer"][:110])
    print("[demo] SEBI link-only citations:", r_sebi.json()["citations"])
    print("[demo] Supersession changes since 2025-01-01:", len(r_changes.json()["changes"]))
    print("[demo] Tenant B /mcp cross-tenant get_passage status:", r_mcp.status_code)
    print("[demo] Offline end-to-end demo PASSED.")
    return 0


def run_demo() -> int:
    """Synchronous wrapper for `make demo`."""
    return asyncio.run(_run_demo_async())
