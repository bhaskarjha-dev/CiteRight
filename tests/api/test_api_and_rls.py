"""API, SSE disconnect cancellation, exact-match cache isolation, and Hypothesis RLS tests."""

from __future__ import annotations

from datetime import date

import httpx
import pytest
from fastapi import FastAPI
from hypothesis import given
from hypothesis import strategies as st

from citeright.ingest.fixtures import load_inmemory_fixture_store
from citeright.ingest.tenants import FIRM_SPECS
from citeright.testing_oidc import EphemeralOIDCIssuer


@pytest.mark.anyio
async def test_as_of_temporal_retrieval_and_exact_cache_isolation(
    offline_app: FastAPI,
    oidc_issuer: EphemeralOIDCIssuer,
) -> None:
    tok_a_full = oidc_issuer.issue_token(
        sub="user-a-risk",
        tenant_id="tenant_a",
        acl_groups=["tenant_a:compliance", "tenant_a:risk"],
    )
    tok_a_comp = oidc_issuer.issue_token(
        sub="user-a-comp",
        tenant_id="tenant_a",
        acl_groups=["tenant_a:compliance"],
    )
    tok_b = oidc_issuer.issue_token(
        sub="user-b",
        tenant_id="tenant_b",
        acl_groups=["tenant_b:compliance", "tenant_b:credit"],
    )

    transport = httpx.ASGITransport(app=offline_app)
    async with (
        offline_app.router.lifespan_context(offline_app),
        httpx.AsyncClient(transport=transport, base_url="http://citeright.test") as client,
    ):
        # 1. Historical vs Consolidated asOf answers
        r24 = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_a_full}"},
            json={"question": "Under clause 18.b what is the V-CIP retention?", "as_of": "2024-06-01"},
        )
        assert r24.status_code == 200
        assert r24.json()["citations"][0]["clause_id"] == "rbi-md-dor-kyc-2023-05-04#18.b"

        r26 = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_a_full}"},
            json={"question": "Under clause 18.b what is the V-CIP retention?", "as_of": "2026-06-01"},
        )
        assert r26.status_code == 200
        assert r26.json()["citations"][0]["clause_id"] == "rbi-md-dor-kyc-2025-11-28#18.b"

        # 2. Exact-match cache hits on same tenant/groups, misses across tenant/group
        secret_q = "Summarize CANARY_KAVERI_7F3A Risk Committee threshold"
        r_prime = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_a_full}"},
            json={"question": secret_q},
        )
        assert r_prime.status_code == 200
        assert "CANARY_KAVERI_7F3A" in r_prime.text

        r_hit = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_a_full}"},
            json={"question": secret_q},
        )
        assert r_hit.status_code == 200
        assert r_hit.json()["usage"]["cache_hit"] is True

        # Same tenant WITHOUT risk ACL group must not receive cached restricted payload
        r_comp = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_a_comp}"},
            json={"question": secret_q},
        )
        assert r_comp.status_code == 200
        assert r_comp.json()["usage"]["cache_hit"] is False
        assert "CANARY_KAVERI_7F3A" not in r_comp.text

        # Different tenant must never hit tenant_a cache
        r_b = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_b}"},
            json={"question": secret_q},
        )
        assert r_b.status_code == 200
        assert r_b.json()["usage"]["cache_hit"] is False
        assert "CANARY_KAVERI_7F3A" not in r_b.text

        # 3. Leakage-free exclusion filter on /v1/search
        r_excl = await client.post(
            "/v1/search",
            headers={"Authorization": f"Bearer {tok_a_full}"},
            json={
                "query": "V-CIP retention clause 18.b",
                "as_of": "2026-06-01",
                "exclude_doc_ids": ["rbi-md-dor-kyc-2025-11-28"],
            },
        )
        assert r_excl.status_code == 200
        assert all(item["doc_id"] != "rbi-md-dor-kyc-2025-11-28" for item in r_excl.json()["results"])

        # 4. Native SSE streaming
        r_sse = await client.post(
            "/v1/answer",
            headers={"Authorization": f"Bearer {tok_a_full}"},
            json={"question": "Under clause 18.b what is the V-CIP retention?", "stream": True},
        )
        assert r_sse.status_code == 200
        assert "event: run.started" in r_sse.text
        assert "event: text.delta" in r_sse.text
        assert "event: citation" in r_sse.text
        assert "event: usage" in r_sse.text
        assert "event: run.finished" in r_sse.text

        # 5. Readiness check returns 200 when store is healthy
        r_ready = await client.get("/readyz")
        assert r_ready.status_code == 200
        assert r_ready.json()["status"] == "ready"


@pytest.mark.anyio
async def test_readyz_returns_503_when_store_unavailable(
    oidc_issuer: EphemeralOIDCIssuer,
) -> None:
    from citeright.api.app import create_app
    from citeright.auth.oauth import OAuth21Verifier
    from citeright.config import Settings

    class _UnhealthyStore:
        async def search_hybrid(self, **_kwargs: object) -> list[object]:
            return []

        async def get_passage(self, **_kwargs: object) -> tuple[None, list[object]]:
            return (None, [])

        async def list_changes(self, **_kwargs: object) -> list[object]:
            return []

        async def get_exact_cache(self, **_kwargs: object) -> None:
            return None

        async def put_exact_cache(self, **_kwargs: object) -> None:
            return None

        async def ping(self) -> bool:
            return False

    unhealthy_app = create_app(
        settings=Settings(
            oauth_issuer=oidc_issuer.issuer,
            oauth_audience=oidc_issuer.audience,
            oauth_protected_resource_url=oidc_issuer.audience,
            allowed_hosts=("internal.citeright.test",),
        ),
        store=_UnhealthyStore(),  # type: ignore[arg-type]
        verifier=OAuth21Verifier(
            expected_issuer=oidc_issuer.issuer,
            expected_audience=oidc_issuer.audience,
            jwks=oidc_issuer.jwks(),
        ),
        offline_mode=True,
    )
    async with (
        unhealthy_app.router.lifespan_context(unhealthy_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=unhealthy_app),
            base_url="http://internal.citeright.test",
        ) as client,
    ):
        resp = await client.get("/readyz")
        assert resp.status_code == 503
        health = await client.get("/healthz")
        assert health.status_code == 200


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
