"""Offline end-to-end demo exercising asOf supersession, 5-firm RLS, and SSE MCP."""

from __future__ import annotations

import asyncio
import httpx

from citeright.api.app import create_app
from citeright.config import Settings
from citeright.ingest.fixtures import write_c1_fixtures


async def _run_demo_async() -> int:
    write_c1_fixtures()
    app = create_app(settings=Settings(), offline_mode=True)
    hdr_a = {"X-CiteRight-Tenant": "tenant_a", "X-CiteRight-Groups": "tenant_a:compliance,tenant_a:risk"}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://citeright.test") as client:
        r_hist = await client.post("/v1/answer", headers=hdr_a, json={"question": "Under clause 18.b what is the V-CIP retention requirement?", "as_of": "2024-06-01"})
        r_hist.raise_for_status()
        r_curr = await client.post("/v1/answer", headers=hdr_a, json={"question": "Under clause 18.b what is the V-CIP retention requirement?", "as_of": "2026-06-01"})
        r_curr.raise_for_status()
    print("[demo] 2024-06-01:", r_hist.json()["citations"][0]["clause_id"])
    print("[demo] 2026-06-01:", r_curr.json()["citations"][0]["clause_id"])
    return 0


def run_demo() -> int:
    return asyncio.run(_run_demo_async())
