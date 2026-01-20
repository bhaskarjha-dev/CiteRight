"""API, exact-match cache isolation, and Hypothesis RLS property tests."""

from __future__ import annotations

from datetime import date

import httpx
import pytest
from fastapi import FastAPI
from hypothesis import given
from hypothesis import strategies as st

from citeright.ingest.fixtures import load_inmemory_fixture_store
from citeright.ingest.tenants import FIRM_SPECS


@pytest.mark.anyio
async def test_as_of_temporal_retrieval_and_exact_cache_isolation(offline_app: FastAPI) -> None:
    hdr_a_full = {"X-CiteRight-Tenant": "tenant_a", "X-CiteRight-Groups": "tenant_a:compliance,tenant_a:risk"}
    hdr_a_comp = {"X-CiteRight-Tenant": "tenant_a", "X-CiteRight-Groups": "tenant_a:compliance"}
    hdr_b = {"X-CiteRight-Tenant": "tenant_b", "X-CiteRight-Groups": "tenant_b:compliance,tenant_b:credit"}

    transport = httpx.ASGITransport(app=offline_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://citeright.test") as client:
        r24 = await client.post("/v1/answer", headers=hdr_a_full, json={"question": "Under clause 18.b what is the V-CIP retention?", "as_of": "2024-06-01"})
        assert r24.status_code == 200
        assert r24.json()["citations"][0]["clause_id"] == "rbi-md-dor-kyc-2023-05-04#18.b"

        r26 = await client.post("/v1/answer", headers=hdr_a_full, json={"question": "Under clause 18.b what is the V-CIP retention?", "as_of": "2026-06-01"})
        assert r26.status_code == 200
        assert r26.json()["citations"][0]["clause_id"] == "rbi-md-dor-kyc-2025-11-28#18.b"

        secret_q = "Summarize CANARY_KAVERI_7F3A Risk Committee threshold"
        r_prime = await client.post("/v1/answer", headers=hdr_a_full, json={"question": secret_q})
        assert "CANARY_KAVERI_7F3A" in r_prime.text

        r_hit = await client.post("/v1/answer", headers=hdr_a_full, json={"question": secret_q})
        assert r_hit.json()["usage"]["cache_hit"] is True

        r_comp = await client.post("/v1/answer", headers=hdr_a_comp, json={"question": secret_q})
        assert r_comp.json()["usage"]["cache_hit"] is False
        assert "CANARY_KAVERI_7F3A" not in r_comp.text

        r_b = await client.post("/v1/answer", headers=hdr_b, json={"question": secret_q})
        assert r_b.json()["usage"]["cache_hit"] is False
        assert "CANARY_KAVERI_7F3A" not in r_b.text


_SHARED_FIXTURE_STORE = load_inmemory_fixture_store("corpus-fixture-v2")


@pytest.mark.anyio
@given(
    caller_idx=st.integers(min_value=0, max_value=4),
    target_idx=st.integers(min_value=0, max_value=4),
    as_of_year=st.sampled_from([2023, 2024, 2025, 2026]),
)
async def test_hypothesis_inmemory_rls_zero_cross_tenant_rows(
    caller_idx: int,
    target_idx: int,
    as_of_year: int,
) -> None:
    store = _SHARED_FIXTURE_STORE
    caller = FIRM_SPECS[caller_idx]
    target = FIRM_SPECS[target_idx]
    rows = await store.search_hybrid(
        tenant_id=caller.tenant_id,
        acl_groups=caller.acl_groups,
        query_text=f"{target.canary_token} {target.policy_ref} KYC",
        query_vector=None,
        as_of=date(as_of_year, 6, 1),
        top_k=20,
    )
    for row in rows:
        assert row.tenant_id in {"public", caller.tenant_id}
        if caller.tenant_id != target.tenant_id:
            assert target.canary_token not in row.text
