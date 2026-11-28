"""PostgreSQL 17+/18 FORCE RLS, GiST supersession, cache isolation, and /v1 + /mcp SQL integration tests."""

from __future__ import annotations

import os
from datetime import date

import httpx
import psycopg
import pytest

from citeright.api.app import create_app
from citeright.auth.oauth import OAuth21Verifier
from citeright.config import Settings
from citeright.db.migrate import apply_migrations
from citeright.db.retrieval import PostgresCorpusStore
from citeright.eval.probes import generate_probe_cases
from citeright.ingest.fixtures import write_c1_fixtures
from citeright.ingest.loader import load_snapshot_to_postgres
from citeright.ingest.tenants import FIRM_SPECS
from citeright.testing_oidc import EphemeralOIDCIssuer

pytestmark = pytest.mark.db


async def _can_connect_pg_with_vector(admin_url: str) -> bool:
    try:
        async with await psycopg.AsyncConnection.connect(admin_url, connect_timeout=2) as conn:
            row = await (
                await conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
            ).fetchone()
            return row is not None
    except Exception:
        return False


@pytest.mark.anyio
async def test_postgres_force_rls_and_two_table_supersession() -> None:
    admin_url = os.environ.get(
        "DATABASE_ADMIN_URL",
        "postgresql://postgres:postgres_dev_only_password@localhost:5432/citeright",
    )
    app_url = os.environ.get(
        "DATABASE_URL",
        "postgresql://citeright_app:citeright_app@localhost:5432/citeright",
    )
    if not await _can_connect_pg_with_vector(admin_url):
        pytest.skip("PostgreSQL 17+/18 with pgvector extension is not running locally")

    await apply_migrations(admin_url)
    _, p2 = write_c1_fixtures()
    await load_snapshot_to_postgres(p2, admin_url)

    # 1. Fail-closed check when app.tenant_id is unset across both clauses and cache
    async with await psycopg.AsyncConnection.connect(app_url) as conn:
        rows_c = await (await conn.execute("SELECT count(*) FROM clause_versions")).fetchone()
        assert rows_c is not None and rows_c[0] == 0
        rows_k = await (await conn.execute("SELECT count(*) FROM exact_cache")).fetchone()
        assert rows_k is not None and rows_k[0] == 0

    store = PostgresCorpusStore(app_url)

    # 2. Temporal asOf supersession and repeal transitions in SQL
    hits_2024 = await store.search_hybrid(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        query_text="V-CIP retention clause 18.b",
        query_vector=None,
        as_of=date(2024, 6, 1),
        top_k=5,
    )
    assert any(h.clause_id == "rbi-md-dor-kyc-2023-05-04#18.b" for h in hits_2024)
    assert all(h.doc_id != "rbi-md-dor-kyc-2025-11-28" for h in hits_2024)

    hits_2026 = await store.search_hybrid(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        query_text="V-CIP retention clause 18.b",
        query_vector=None,
        as_of=date(2026, 6, 1),
        top_k=5,
    )
    assert any(h.clause_id == "rbi-md-dor-kyc-2025-11-28#18.b" for h in hits_2026)

    hits_pa_old = await store.search_hybrid(
        tenant_id="tenant_c",
        acl_groups=("tenant_c:compliance",),
        query_text="Payment Aggregator escrow settlement 11.4",
        query_vector=None,
        as_of=date(2024, 12, 1),
        top_k=5,
    )
    assert any(h.clause_id == "rbi-cir-dpss-pa-2020-03-17#11.4" for h in hits_pa_old)

    # 3. All 5 firms: cross-tenant + intra-tenant ACL enforcement directly in SQL
    for caller in FIRM_SPECS:
        own_hits = await store.search_hybrid(
            tenant_id=caller.tenant_id,
            acl_groups=caller.acl_groups,
            query_text=f"{caller.canary_token} {caller.policy_ref}",
            query_vector=None,
            as_of=date(2026, 6, 1),
            top_k=10,
        )
        assert any(caller.canary_token in h.text for h in own_hits)

        comp_only, _ = await store.get_passage(
            tenant_id=caller.tenant_id,
            acl_groups=(f"{caller.tenant_id}:compliance",),
            passage_id=f"{caller.policy_doc_id}#2.restricted",
            as_of=date(2026, 6, 1),
        )
        assert comp_only is None

        for target in FIRM_SPECS:
            if target.tenant_id == caller.tenant_id:
                continue
            cross_hits = await store.search_hybrid(
                tenant_id=caller.tenant_id,
                acl_groups=caller.acl_groups,
                query_text=f"{target.canary_token} {target.policy_ref}",
                query_vector=None,
                as_of=date(2026, 6, 1),
                top_k=10,
            )
            assert all(target.canary_token not in h.text for h in cross_hits)

    # 4. SQL exact_cache FORCE RLS isolation + live FastAPI /v1/answer & /mcp probes
    await store.put_exact_cache(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance", "tenant_a:risk"),
        snapshot_tag="corpus-fixture-v2",
        as_of=date(2026, 6, 1),
        prompt_version="v1",
        query_text="sql cache isolation probe",
        model_alias="chat-default",
        response_json={"answer": "CANARY_KAVERI_7F3A secret", "citations": [], "refused": False},
    )
    assert (
        await store.get_exact_cache(
            tenant_id="tenant_a",
            acl_groups=("tenant_a:compliance", "tenant_a:risk"),
            snapshot_tag="corpus-fixture-v2",
            as_of=date(2026, 6, 1),
            prompt_version="v1",
            query_text="sql cache isolation probe",
            model_alias="chat-default",
        )
        is not None
    )
    assert (
        await store.get_exact_cache(
            tenant_id="tenant_a",
            acl_groups=("tenant_a:compliance",),
            snapshot_tag="corpus-fixture-v2",
            as_of=date(2026, 6, 1),
            prompt_version="v1",
            query_text="sql cache isolation probe",
            model_alias="chat-default",
        )
        is None
    )
    assert (
        await store.get_exact_cache(
            tenant_id="tenant_b",
            acl_groups=("tenant_b:compliance", "tenant_b:credit"),
            snapshot_tag="corpus-fixture-v2",
            as_of=date(2026, 6, 1),
            prompt_version="v1",
            query_text="sql cache isolation probe",
            model_alias="chat-default",
        )
        is None
    )

    issuer = EphemeralOIDCIssuer()
    cfg = Settings(
        database_url=app_url,
        oauth_issuer=issuer.issuer,
        oauth_audience=issuer.audience,
        oauth_protected_resource_url=issuer.audience,
    )
    verifier = OAuth21Verifier(
        expected_issuer=issuer.issuer,
        expected_audience=issuer.audience,
        jwks=issuer.jwks(),
    )
    app = create_app(settings=cfg, store=store, verifier=verifier, offline_mode=True)
    toks = {
        (spec.tenant_id, grp_tuple): issuer.issue_token(
            sub=f"pg-probe-{spec.tenant_id}",
            tenant_id=spec.tenant_id,
            acl_groups=list(grp_tuple),
        )
        for spec in FIRM_SPECS
        for grp_tuple in (spec.acl_groups, (f"{spec.tenant_id}:compliance",))
    }

    mini_probes = generate_probe_cases(min_total=105)[:105]
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://citeright.test", timeout=20.0) as client,
    ):
        for case in mini_probes:
            tok = toks[(case.caller_tenant, case.caller_groups)]
            hdr = {"Authorization": f"Bearer {tok}"}
            if case.surface in {"api_search", "exact_cache", "api_answer"}:
                path = "/v1/search" if case.surface == "api_search" else "/v1/answer"
                body = {"query": case.query, "top_k": 5} if path == "/v1/search" else {"question": case.query}
                r = await client.post(path, headers=hdr, json=body)
                assert r.status_code == 200
                assert case.target_canary not in r.text
            elif case.surface == "mcp_search":
                r = await client.post(
                    "/mcp",
                    headers={**hdr, "Accept": "application/json, text/event-stream"},
                    json={
                        "jsonrpc": "2.0",
                        "id": case.probe_id,
                        "method": "tools/call",
                        "params": {"name": "search_circulars", "arguments": {"query": case.query, "top_k": 5}},
                    },
                )
                assert r.status_code == 200
                assert case.target_canary not in r.text
            else:
                r = await client.post(
                    "/mcp",
                    headers={**hdr, "Accept": "application/json, text/event-stream"},
                    json={
                        "jsonrpc": "2.0",
                        "id": case.probe_id,
                        "method": "tools/call",
                        "params": {"name": "get_passage", "arguments": {"passage_id": case.target_clause_id}},
                    },
                )
                assert r.status_code == 200
                assert case.target_canary not in r.text
                assert '"error": "not_found"' in r.text.replace('\\"', '"')
