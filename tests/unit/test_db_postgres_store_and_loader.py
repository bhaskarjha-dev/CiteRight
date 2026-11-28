"""Unit tests for PostgresCorpusStore RLS sequencing, migration runner, and C1 loader."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

import pytest

from citeright.config import REPO_ROOT
from citeright.db.migrate import apply_migrations
from citeright.db.retrieval import PostgresCorpusStore
from citeright.ingest.loader import load_snapshot_to_postgres


class _FakeCursor:
    def __init__(self, fetchall_rows: list[Any] | None = None, fetchone_row: Any = None) -> None:
        self._fetchall_rows = fetchall_rows or []
        self._fetchone_row = fetchone_row

    async def fetchall(self) -> list[Any]:
        return list(self._fetchall_rows)

    async def fetchone(self) -> Any:
        return self._fetchone_row


class _FakeTransaction:
    def __init__(self, conn: _FakeAsyncConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeTransaction:
        self._conn.events.append(("BEGIN", None))
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._conn.events.append(("ROLLBACK" if exc_type else "COMMIT", None))


class _FakeAsyncConn:
    def __init__(self, queued_cursors: Sequence[_FakeCursor] | None = None) -> None:
        self.events: list[tuple[str, Any]] = []
        self._queue = list(queued_cursors or [])

    async def __aenter__(self) -> _FakeAsyncConn:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def transaction(self) -> _FakeTransaction:
        return _FakeTransaction(self)

    async def execute(self, sql: str, params: Any = None) -> _FakeCursor:
        self.events.append((" ".join(sql.split()), params))
        if self._queue:
            return self._queue.pop(0)
        return _FakeCursor()


def _sample_pg_row(clause_id: str = "rbi-md#18.b") -> dict[str, Any]:
    return {
        "clause_version_id": f"{clause_id}@2025-11-28",
        "clause_id": clause_id,
        "doc_id": "rbi-md-dor-kyc-2025-11-28",
        "doc_title": "RBI Master Direction on KYC",
        "issuer": "RBI",
        "official_ref": "RBI/2025-26/100",
        "version": date(2025, 11, 28),
        "effective_from": date(2025, 11, 28),
        "superseded_on": None,
        "applies_to": ["commercial_bank"],
        "heading_path": ["Chapter V"],
        "page_start": 12,
        "page_end": 12,
        "char_start": 0,
        "char_end": 120,
        "text": "V-CIP recordings must be stored safely.",
        "text_sha256": "a" * 64,
        "link_only": False,
        "source_url": "https://www.rbi.org.in/kyc.pdf",
        "tenant_id": "public",
        "classification": "public",
        "rrf_score": 0.049,
        "lex_rank": 1,
        "vec_rank": 2,
        "id_rank": None,
    }


@pytest.mark.anyio
async def test_postgres_store_sets_read_only_rls_and_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_search_conn = _FakeAsyncConn(
        queued_cursors=[
            _FakeCursor(),  # SET TRANSACTION READ ONLY
            _FakeCursor(),  # set_config tenant_id
            _FakeCursor(),  # set_config acl_groups
            _FakeCursor(),  # SET LOCAL hnsw.iterative_scan
            _FakeCursor(fetchall_rows=[_sample_pg_row()]),
        ]
    )

    async def fake_connect(*_args: Any, **_kwargs: Any) -> _FakeAsyncConn:
        return fake_search_conn

    monkeypatch.setattr("citeright.db.retrieval.psycopg.AsyncConnection.connect", fake_connect)
    store = PostgresCorpusStore(
        "postgresql://citeright_app:x@localhost:5432/citeright", lexical_backend="pg_textsearch"
    )
    hits = await store.search_hybrid(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        query_text="RBI/2025-26/100 clause 18.b",
        query_vector=[0.1, 0.2, 0.3],
        as_of=date(2026, 6, 1),
        include_superseded=False,
        applies_to="commercial_bank",
        exclude_doc_ids=("old-doc",),
        exclude_clause_ids=("old-doc#1",),
        top_k=5,
        mode="hybrid",
    )
    assert len(hits) == 1
    assert hits[0].clause_id == "rbi-md#18.b"
    sql_log = [sql for sql, _ in fake_search_conn.events]
    assert sql_log[1] == "SET TRANSACTION READ ONLY"
    assert "set_config('app.tenant_id'" in sql_log[2]
    assert "set_config('app.acl_groups'" in sql_log[3]
    assert "hnsw.iterative_scan" in sql_log[4]
    assert "<@> to_bm25query" in sql_log[5]

    # get_passage absent -> identical (None, [])
    absent_conn = _FakeAsyncConn(
        queued_cursors=[_FakeCursor(), _FakeCursor(), _FakeCursor(), _FakeCursor(fetchone_row=None)]
    )

    async def fake_connect_absent(*_args: Any, **_kwargs: Any) -> _FakeAsyncConn:
        return absent_conn

    monkeypatch.setattr("citeright.db.retrieval.psycopg.AsyncConnection.connect", fake_connect_absent)
    c_none, ch_none = await store.get_passage(
        tenant_id="tenant_b",
        acl_groups=("tenant_b:compliance",),
        passage_id="missing#1",
        as_of=date(2026, 6, 1),
    )
    assert c_none is None and ch_none == []

    # get_passage present + lineage + list_changes + exact_cache put/get
    present_conn = _FakeAsyncConn(
        queued_cursors=[
            _FakeCursor(),
            _FakeCursor(),
            _FakeCursor(),
            _FakeCursor(fetchone_row=_sample_pg_row()),
            _FakeCursor(
                fetchall_rows=[
                    {
                        "source_doc_id": "rbi-md-dor-kyc-2025-11-28",
                        "target_doc_id": "rbi-md-dor-kyc-2023-05-04",
                        "relation_type": "supersedes",
                        "effective_from": date(2025, 11, 28),
                        "affected_clauses": ["18.b"],
                        "evidence_note": "Consolidated replacement",
                        "snapshot_tag": "corpus-fixture-v2",
                    }
                ]
            ),
        ]
    )

    async def fake_connect_present(*_args: Any, **_kwargs: Any) -> _FakeAsyncConn:
        return present_conn

    monkeypatch.setattr("citeright.db.retrieval.psycopg.AsyncConnection.connect", fake_connect_present)
    cand, changes = await store.get_passage(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        passage_id="rbi-md#18.b",
        as_of=date(2026, 6, 1),
    )
    assert cand is not None and len(changes) == 1

    changes_conn = _FakeAsyncConn(
        queued_cursors=[
            _FakeCursor(),
            _FakeCursor(),
            _FakeCursor(),
            _FakeCursor(
                fetchall_rows=[
                    {
                        "source_doc_id": "s1",
                        "target_doc_id": "t1",
                        "relation_type": "amends",
                        "effective_from": date(2025, 5, 8),
                        "affected_clauses": [],
                        "evidence_note": "note",
                        "snapshot_tag": "corpus-fixture-v2",
                    }
                ]
            ),
        ]
    )
    monkeypatch.setattr(
        "citeright.db.retrieval.psycopg.AsyncConnection.connect",
        lambda *_a, **_kw: _async_val(changes_conn),
    )
    listed = await store.list_changes(
        tenant_id="tenant_a", acl_groups=("tenant_a:compliance",), since_date=date(2025, 1, 1)
    )
    assert len(listed) == 1

    cache_conn = _FakeAsyncConn(
        queued_cursors=[
            _FakeCursor(),
            _FakeCursor(),
            _FakeCursor(),
            _FakeCursor(fetchone_row={"response_json": {"answer": "cached", "ts": str(datetime(2026, 1, 1))}}),
        ]
    )
    monkeypatch.setattr(
        "citeright.db.retrieval.psycopg.AsyncConnection.connect",
        lambda *_a, **_kw: _async_val(cache_conn),
    )
    cached = await store.get_exact_cache(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        snapshot_tag="corpus-fixture-v2",
        as_of=date(2026, 6, 1),
        prompt_version="v1",
        query_text="hello?",
        model_alias="chat-default",
    )
    assert cached is not None and cached["answer"] == "cached"

    put_conn = _FakeAsyncConn()
    monkeypatch.setattr(
        "citeright.db.retrieval.psycopg.AsyncConnection.connect",
        lambda *_a, **_kw: _async_val(put_conn),
    )
    await store.put_exact_cache(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        snapshot_tag="corpus-fixture-v2",
        as_of=date(2026, 6, 1),
        prompt_version="v1",
        query_text="hello?",
        model_alias="chat-default",
        response_json={"answer": "cached"},
    )
    assert any("INSERT INTO exact_cache" in sql for sql, _ in put_conn.events)


async def _async_val(val: Any) -> Any:
    return val


@pytest.mark.anyio
async def test_apply_migrations_and_load_snapshot_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    mig_conn = _FakeAsyncConn(
        queued_cursors=[
            _FakeCursor(),
            _FakeCursor(fetchall_rows=[("001_extensions_and_roles.sql",)]),
        ]
    )
    monkeypatch.setattr(
        "citeright.db.migrate.psycopg.AsyncConnection.connect",
        lambda *_a, **_kw: _async_val(mig_conn),
    )
    applied = await apply_migrations("postgresql://postgres:x@localhost:5432/citeright")
    assert "001_extensions_and_roles.sql" not in applied
    assert "002_documents_and_supersession.sql" in applied
    assert "003_tenants_cache_and_rls.sql" in applied

    load_conn = _FakeAsyncConn()
    monkeypatch.setattr(
        "citeright.ingest.loader.psycopg.AsyncConnection.connect",
        lambda *_a, **_kw: _async_val(load_conn),
    )
    manifest_path = REPO_ROOT / "contracts/c1/fixtures/corpus-fixture-v2/manifest.json"
    counts = await load_snapshot_to_postgres(manifest_path, "postgresql://postgres:x@localhost:5432/citeright")
    assert counts["tenants"] == 5
    assert counts["documents"] >= 10
    assert counts["clauses"] >= 15
    assert any("INSERT INTO tenant_controls" in sql for sql, _ in load_conn.events)
    assert any("INSERT INTO clause_versions" in sql for sql, _ in load_conn.events)


@pytest.mark.anyio
async def test_postgres_ping_and_loader_cached_embedding_hydration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import hashlib
    import json

    from citeright.db.retrieval import format_contextual_clause_text

    ok_conn = _FakeAsyncConn(queued_cursors=[_FakeCursor(fetchone_row={"reg": "clause_versions"})])
    monkeypatch.setattr(
        "citeright.db.retrieval.psycopg.AsyncConnection.connect",
        lambda *_a, **_kw: _async_val(ok_conn),
    )
    store = PostgresCorpusStore("postgresql://citeright_app:x@localhost:5432/citeright")
    assert await store.ping() is True

    async def _fail_connect(*_a: Any, **_kw: Any) -> _FakeAsyncConn:
        raise RuntimeError("db offline")

    monkeypatch.setattr("citeright.db.retrieval.psycopg.AsyncConnection.connect", _fail_connect)
    assert await store.ping() is False

    manifest_path = REPO_ROOT / "contracts/c1/fixtures/corpus-fixture-v2/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs_by_id = {d["doc_id"]: d for d in manifest["documents"]}
    first_clause = json.loads((manifest_path.parent / "clauses.jsonl").read_text(encoding="utf-8").splitlines()[0])
    doc = docs_by_id[first_clause["doc_id"]]
    ctx_text = format_contextual_clause_text(
        doc_title=str(first_clause.get("doc_title") or doc["title"]),
        official_ref=str(first_clause.get("official_ref") or doc["official_ref"]),
        issuer=str(first_clause.get("issuer") or doc["issuer"]),
        effective_from=str(first_clause["effective_from"]),
        applies_to=first_clause.get("applies_to") or doc["applies_to"],
        heading_path=first_clause.get("heading_path", []),
        text=str(first_clause["text"]),
    )
    ctx_sha = hashlib.sha256(ctx_text.encode("utf-8")).hexdigest()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    vec = [0.25] + [0.0] * 767
    (cache_dir / "multilingual_e5_base_ctx.jsonl").write_text(
        json.dumps({"sha": ctx_sha, "vec": vec}) + "\n",
        encoding="utf-8",
    )

    load_conn = _FakeAsyncConn()
    monkeypatch.setattr(
        "citeright.ingest.loader.psycopg.AsyncConnection.connect",
        lambda *_a, **_kw: _async_val(load_conn),
    )
    counts = await load_snapshot_to_postgres(
        manifest_path,
        "postgresql://postgres:x@localhost:5432/citeright",
        cache_dir=cache_dir,
    )
    assert counts["embedded"] >= 1
    clause_inserts = [params for sql, params in load_conn.events if "INSERT INTO clause_versions" in sql]
    assert clause_inserts[0]["embedding"] is not None
    assert clause_inserts[0]["embedding_model"] == "intfloat/multilingual-e5-base#ctx"
