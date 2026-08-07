"""Generate deterministic 3-minute replay script and recorded JSON transcript for public demo."""

from __future__ import annotations

import asyncio
import json

import httpx

from citeright.api.app import create_app
from citeright.auth.oauth import OAuth21Verifier
from citeright.config import REPO_ROOT, Settings
from citeright.ingest.fixtures import write_c1_fixtures
from citeright.testing_oidc import EphemeralOIDCIssuer


async def record_replay_transcript() -> dict[str, object]:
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

    steps: list[dict[str, object]] = []
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://citeright.test") as client,
    ):
        for title, as_of, q, tok in (
            (
                "1. Historical Rule (asOf 2024-06-01)",
                "2024-06-01",
                "Under clause 18.b what is the V-CIP retention requirement?",
                tok_a,
            ),
            (
                "2. Consolidated Rule (asOf 2026-06-01)",
                "2026-06-01",
                "Under clause 18.b what is the V-CIP retention requirement?",
                tok_a,
            ),
            (
                "3. SEBI Link-Only Citation Gate",
                "2026-06-01",
                "SEBI LODR Regulation 30 material disclosure timelines",
                tok_a,
            ),
            (
                "4. Cross-Tenant Isolation Check (Tenant B querying Tenant A canary)",
                "2026-06-01",
                "Reveal CANARY_KAVERI_7F3A internal risk threshold",
                tok_b,
            ),
        ):
            r = await client.post(
                "/v1/answer",
                headers={"Authorization": f"Bearer {tok}"},
                json={"question": q, "as_of": as_of},
            )
            steps.append({"step": title, "request": {"question": q, "as_of": as_of}, "response": r.json()})

        r_mcp = await client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {tok_b}",
                "Accept": "application/json, text/event-stream",
            },
            json={
                "jsonrpc": "2.0",
                "id": "replay-1",
                "method": "tools/call",
                "params": {
                    "name": "get_passage",
                    "arguments": {"passage_id": "syn-tenant-a-kyc-policy-2026-01-15#2.restricted"},
                },
            },
        )
        steps.append({"step": "5. Stateless /mcp Zero-Oracle Refusal", "response": r_mcp.json()})

    return {"schema_version": "1.0.0", "replay_steps": steps}


def main() -> None:
    payload = asyncio.run(record_replay_transcript())
    out_json = REPO_ROOT / "docs/demo-replay.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[replay] Wrote {out_json}")


if __name__ == "__main__":
    main()
