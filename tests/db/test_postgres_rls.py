"""PostgreSQL 17+/18 FORCE RLS, GiST supersession, and hybrid RRF SQL integration tests."""

from __future__ import annotations

import os
from datetime import date

import psycopg
import pytest

from citeright.config import REPO_ROOT
from citeright.db.migrate import apply_migrations
from citeright.db.retrieval import PostgresCorpusStore
from citeright.ingest.fixtures import write_c1_fixtures
from citeright.ingest.loader import load_snapshot_to_postgres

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

    # 1. Fail-closed check when app.tenant_id is unset
    async with await psycopg.AsyncConnection.connect(app_url) as conn:
        rows = await (await conn.execute("SELECT count(*) FROM clause_versions")).fetchone()
        assert rows is not None and rows[0] == 0

    # 2. Live RRF + RLS + asOf checks
    store = PostgresCorpusStore(app_url)
    hits_2024 = await store.search_hybrid(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        query_text="V-CIP retention clause 18.b",
        query_vector=None,
        as_of=date(2024, 6, 1),
        top_k=5,
    )
    assert any(h.clause_id == "rbi-md-dor-kyc-2023-05-04#18.b" for h in hits_2024)

    hits_b = await store.search_hybrid(
        tenant_id="tenant_b",
        acl_groups=("tenant_b:compliance", "tenant_b:credit"),
        query_text="CANARY_KAVERI_7F3A",
        query_vector=None,
        as_of=date(2026, 6, 1),
        top_k=10,
    )
    assert all("CANARY_KAVERI_7F3A" not in h.text for h in hits_b)
    _ = REPO_ROOT
