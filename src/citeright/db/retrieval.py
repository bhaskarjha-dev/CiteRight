"""Retrieval interfaces, PG 17+/18 FORCE RLS executor, and deterministic fixture store."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, LiteralString, Protocol, cast

import numpy as np
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

QUERIES_DIR = Path(__file__).resolve().parent / "queries"
HYBRID_RRF_SQL = (QUERIES_DIR / "hybrid_rrf_rls.sql").read_text(encoding="utf-8")
PG_TEXTSEARCH_RRF_SQL = (QUERIES_DIR / "lexical_pg_textsearch.sql").read_text(encoding="utf-8")

_REF_PATTERN = re.compile(
    r"(?:RBI/(?:[A-Za-z0-9-]+/)?\d{4}-\d{2}/\d+|"
    r"SEBI/[A-Z0-9/\-_]+|"
    r"[A-Z]{2,5}\.[A-Z0-9.\-/]+/\d{4}-\d{2}|"
    r"CANARY_[A-Z0-9_]+|"
    r"FCA/SYSC/[0-9.]+|"
    r"MAS/NOTICE/[0-9]+|"
    r"17-CFR-[0-9.]+|"
    r"[A-Z]{3}/POL/[A-Z]+/\d{4}-\d{2}|"
    r"#[0-9]+(?:\.[a-z0-9]+)*|"
    r"\b(?:[A-Za-z0-9-]+)#(?:[A-Za-z0-9._-]+))",
    re.IGNORECASE,
)

_CLAUSE_SUFFIX_RE = re.compile(
    r"(?:clause|para|paragraph|section|reg|regulation|sysc|disp|trm)\s+([0-9]+(?:\.[a-z0-9]+)*)(?:r)?\b",
    re.IGNORECASE,
)


def extract_clause_suffixes(query: str) -> list[str]:
    """Extract explicit paragraph/clause numbers mentioned in query prose."""
    return [
        re.sub(r"(?<=\d)r$", "", m.strip(".").lower()) for m in _CLAUSE_SUFFIX_RE.findall(query) if m.strip(".")
    ]


def extract_regulatory_refs(query: str) -> list[str]:
    """Extract circular, master-direction, and clause identifiers for exact idref matching."""
    matches = _REF_PATTERN.findall(query)
    seen: list[str] = []
    for item in matches:
        clean = item.strip()
        if clean and clean not in seen:
            seen.append(clean)
    return seen


def _build_websearch_or_query(query: str) -> str:
    """Build disjunctive websearch query so PostgreSQL ts_rank_cd scores natural-language questions cleanly."""
    tokens = [t for t in re.findall(r"[\w\u0900-\u097F]+", query) if len(t) >= 2 or t.isdigit()]
    deduped = list(dict.fromkeys(tokens))[:24]
    return " OR ".join(deduped) if deduped else query.strip()


def normalize_query_sha256(query: str) -> str:
    """Compute canonical SHA-256 of whitespace-normalized lowercase query text."""
    normalized = " ".join(query.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def acl_groups_hash(acl_groups: tuple[str, ...] | list[str]) -> str:
    """Deterministic hash of sorted caller ACL groups for exact-match cache keys."""
    joined = ",".join(sorted({g.strip() for g in acl_groups if g.strip()}))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ClauseCandidate:
    """Single authorized passage candidate returned by retrieval."""

    clause_version_id: str
    clause_id: str
    doc_id: str
    doc_title: str
    issuer: str
    official_ref: str
    version: date
    effective_from: date
    superseded_on: date | None
    applies_to: tuple[str, ...]
    heading_path: tuple[str, ...]
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    text: str
    text_sha256: str
    link_only: bool
    source_url: str
    tenant_id: str
    classification: str
    rrf_score: float
    lex_rank: int | None = None
    dense_rank: int | None = None
    id_rank: int | None = None
    rerank_score: float | None = None
    snapshot_tag: str = "corpus-fixture-v2"


@dataclass(frozen=True, slots=True)
class LineageChange:
    """Document supersession/amendment/repeal record returned by GET /v1/changes."""

    source_doc_id: str
    target_doc_id: str
    relation_type: str
    effective_from: date
    affected_clauses: tuple[str, ...]
    evidence_note: str
    snapshot_tag: str


class CorpusStore(Protocol):
    """Protocol implemented by both PostgreSQL FORCE RLS and in-memory fixture stores."""

    async def search_hybrid(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        query_text: str,
        query_vector: list[float] | None,
        as_of: date,
        top_k: int = 20,
        applies_to: str | None = None,
        include_superseded: bool = False,
        exclude_doc_ids: tuple[str, ...] = (),
        exclude_clause_ids: tuple[str, ...] = (),
        snapshot_tag: str | None = None,
        mode: str = "hybrid",
        lexical_scoring: str | None = None,
        contextual: bool = False,
    ) -> list[ClauseCandidate]: ...

    async def get_passage(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        passage_id: str,
        as_of: date,
        snapshot_tag: str | None = None,
    ) -> tuple[ClauseCandidate | None, list[LineageChange]]: ...

    async def list_changes(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        since_date: date,
    ) -> list[LineageChange]: ...

    async def get_exact_cache(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        snapshot_tag: str,
        as_of: date,
        prompt_version: str,
        query_text: str,
        model_alias: str,
    ) -> dict[str, Any] | None: ...

    async def put_exact_cache(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        snapshot_tag: str,
        as_of: date,
        prompt_version: str,
        query_text: str,
        model_alias: str,
        response_json: dict[str, Any],
        ttl_seconds: int = 3600,
    ) -> None: ...

    async def ping(self) -> bool: ...


def _row_to_candidate(row: dict[str, Any], snapshot_tag: str) -> ClauseCandidate:
    return ClauseCandidate(
        clause_version_id=str(row["clause_version_id"]),
        clause_id=str(row["clause_id"]),
        doc_id=str(row["doc_id"]),
        doc_title=str(row["doc_title"]),
        issuer=str(row["issuer"]),
        official_ref=str(row["official_ref"]),
        version=row["version"],
        effective_from=row["effective_from"],
        superseded_on=row["superseded_on"],
        applies_to=tuple(row["applies_to"]),
        heading_path=tuple(row["heading_path"]),
        page_start=int(row["page_start"]),
        page_end=int(row["page_end"]),
        char_start=int(row["char_start"]),
        char_end=int(row["char_end"]),
        text=str(row["text"]),
        text_sha256=str(row["text_sha256"]),
        link_only=bool(row["link_only"]),
        source_url=str(row["source_url"]),
        tenant_id=str(row["tenant_id"]),
        classification=str(row["classification"]),
        rrf_score=float(row["rrf_score"]),
        lex_rank=int(row["lex_rank"]) if row.get("lex_rank") is not None else None,
        dense_rank=int(row["dense_rank"]) if row.get("dense_rank") is not None else None,
        id_rank=int(row["id_rank"]) if row.get("id_rank") is not None else None,
        snapshot_tag=snapshot_tag,
    )


class PostgresCorpusStore:
    """PostgreSQL 17+/18 store enforcing transaction-local FORCE RLS."""

    def __init__(
        self,
        database_url: str,
        *,
        lexical_backend: str = "ts_rank_cd",
        default_snapshot_tag: str = "corpus-fixture-v2",
    ) -> None:
        self._database_url = database_url
        self._lexical_backend = lexical_backend
        self._default_snapshot_tag = default_snapshot_tag

    async def _set_rls_context(
        self,
        conn: psycopg.AsyncConnection[dict[str, Any]],
        tenant_id: str,
        acl_groups: tuple[str, ...],
    ) -> None:
        await conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
        await conn.execute(
            "SELECT set_config('app.acl_groups', %s, true)",
            (",".join(acl_groups),),
        )

    async def search_hybrid(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        query_text: str,
        query_vector: list[float] | None,
        as_of: date,
        top_k: int = 20,
        applies_to: str | None = None,
        include_superseded: bool = False,
        exclude_doc_ids: tuple[str, ...] = (),
        exclude_clause_ids: tuple[str, ...] = (),
        snapshot_tag: str | None = None,
        mode: str = "hybrid",
        lexical_scoring: str | None = None,
        contextual: bool = False,
    ) -> list[ClauseCandidate]:
        _ = contextual
        backend = lexical_scoring or self._lexical_backend
        sql = PG_TEXTSEARCH_RRF_SQL if backend == "pg_textsearch" else HYBRID_RRF_SQL
        use_vector = query_vector if mode in {"hybrid", "dense"} else None
        if mode in {"hybrid", "lexical"}:
            use_text = query_text if backend == "pg_textsearch" else _build_websearch_or_query(query_text)
        else:
            use_text = ""
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in use_vector) + "]" if use_vector else None
        refs = (
            list(dict.fromkeys(extract_regulatory_refs(query_text) + extract_clause_suffixes(query_text)))
            if mode in {"hybrid", "idref"}
            else []
        )
        snap = snapshot_tag or self._default_snapshot_tag

        conn = cast(
            psycopg.AsyncConnection[dict[str, Any]],
            await psycopg.AsyncConnection.connect(self._database_url, row_factory=dict_row),
        )
        async with conn, conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await self._set_rls_context(conn, tenant_id, acl_groups)
            await conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
            cur = await conn.execute(
                cast(LiteralString, sql),
                {
                    "query_text": use_text,
                    "query_vector": vec_literal,
                    "as_of": as_of,
                    "include_superseded": include_superseded,
                    "applies_to": applies_to,
                    "exclude_doc_ids": list(exclude_doc_ids) if exclude_doc_ids else None,
                    "exclude_clause_ids": (list(exclude_clause_ids) if exclude_clause_ids else None),
                    "extracted_refs": refs,
                    "leg_k": max(20, top_k * 3),
                    "candidate_limit": top_k,
                },
            )
            rows = await cur.fetchall()
        return [_row_to_candidate(r, snap) for r in rows]

    async def get_passage(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        passage_id: str,
        as_of: date,
        snapshot_tag: str | None = None,
    ) -> tuple[ClauseCandidate | None, list[LineageChange]]:
        snap = snapshot_tag or self._default_snapshot_tag
        conn = cast(
            psycopg.AsyncConnection[dict[str, Any]],
            await psycopg.AsyncConnection.connect(self._database_url, row_factory=dict_row),
        )
        async with conn, conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await self._set_rls_context(conn, tenant_id, acl_groups)
            cur = await conn.execute(
                """
                SELECT
                    cv.clause_version_id, cv.clause_id, cv.doc_id, d.title AS doc_title,
                    d.issuer, d.official_ref, cv.version, cv.effective_from, cv.superseded_on,
                    cv.applies_to, cv.heading_path, cv.page_start, cv.page_end, cv.char_start,
                    cv.char_end, cv.text, cv.text_sha256, cv.link_only, cv.source_url,
                    cv.tenant_id, cv.classification, 1.0::float AS rrf_score
                FROM clause_versions cv
                JOIN documents d ON d.doc_id = cv.doc_id
                WHERE (cv.clause_id = %(pid)s OR cv.clause_version_id = %(pid)s)
                  AND cv.in_force @> %(as_of)s::date
                ORDER BY cv.effective_from DESC
                LIMIT 1
                """,
                {"pid": passage_id, "as_of": as_of},
            )
            row = await cur.fetchone()
            if row is None:
                return None, []
            lineage_cur = await conn.execute(
                """
                SELECT source_doc_id, target_doc_id, relation_type, effective_from,
                       affected_clauses, evidence_note, snapshot_tag
                FROM documents_lineage
                WHERE source_doc_id = %(doc_id)s OR target_doc_id = %(doc_id)s
                ORDER BY effective_from DESC
                """,
                {"doc_id": row["doc_id"]},
            )
            lineage_rows = await lineage_cur.fetchall()
        changes = [
            LineageChange(
                source_doc_id=str(lr["source_doc_id"]),
                target_doc_id=str(lr["target_doc_id"]),
                relation_type=str(lr["relation_type"]),
                effective_from=lr["effective_from"],
                affected_clauses=tuple(lr["affected_clauses"]),
                evidence_note=str(lr["evidence_note"]),
                snapshot_tag=str(lr["snapshot_tag"]),
            )
            for lr in lineage_rows
        ]
        return _row_to_candidate(row, snap), changes

    async def list_changes(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        since_date: date,
    ) -> list[LineageChange]:
        conn = cast(
            psycopg.AsyncConnection[dict[str, Any]],
            await psycopg.AsyncConnection.connect(self._database_url, row_factory=dict_row),
        )
        async with conn, conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await self._set_rls_context(conn, tenant_id, acl_groups)
            cur = await conn.execute(
                """
                SELECT source_doc_id, target_doc_id, relation_type, effective_from,
                       affected_clauses, evidence_note, snapshot_tag
                FROM documents_lineage
                WHERE effective_from >= %(since_date)s::date
                ORDER BY effective_from DESC, edge_id DESC
                """,
                {"since_date": since_date},
            )
            rows = await cur.fetchall()
        return [
            LineageChange(
                source_doc_id=str(r["source_doc_id"]),
                target_doc_id=str(r["target_doc_id"]),
                relation_type=str(r["relation_type"]),
                effective_from=r["effective_from"],
                affected_clauses=tuple(r["affected_clauses"]),
                evidence_note=str(r["evidence_note"]),
                snapshot_tag=str(r["snapshot_tag"]),
            )
            for r in rows
        ]

    async def get_exact_cache(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        snapshot_tag: str,
        as_of: date,
        prompt_version: str,
        query_text: str,
        model_alias: str,
    ) -> dict[str, Any] | None:
        qhash = normalize_query_sha256(query_text)
        ahash = acl_groups_hash(acl_groups)
        conn = cast(
            psycopg.AsyncConnection[dict[str, Any]],
            await psycopg.AsyncConnection.connect(self._database_url, row_factory=dict_row),
        )
        async with conn, conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await self._set_rls_context(conn, tenant_id, acl_groups)
            cur = await conn.execute(
                """
                SELECT response_json
                FROM exact_cache
                WHERE tenant_id = %(tenant_id)s
                  AND acl_groups_hash = %(ahash)s
                  AND snapshot_tag = %(snapshot_tag)s
                  AND as_of_key = %(as_of_key)s
                  AND prompt_version = %(prompt_version)s
                  AND normalized_query_sha256 = %(qhash)s
                  AND model_alias = %(model_alias)s
                  AND expires_at > NOW()
                LIMIT 1
                """,
                {
                    "tenant_id": tenant_id,
                    "ahash": ahash,
                    "snapshot_tag": snapshot_tag,
                    "as_of_key": as_of.isoformat(),
                    "prompt_version": prompt_version,
                    "qhash": qhash,
                    "model_alias": model_alias,
                },
            )
            row = await cur.fetchone()
        return dict(row["response_json"]) if row is not None else None

    async def put_exact_cache(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        snapshot_tag: str,
        as_of: date,
        prompt_version: str,
        query_text: str,
        model_alias: str,
        response_json: dict[str, Any],
        ttl_seconds: int = 3600,
    ) -> None:
        qhash = normalize_query_sha256(query_text)
        ahash = acl_groups_hash(acl_groups)
        conn = cast(
            psycopg.AsyncConnection[dict[str, Any]],
            await psycopg.AsyncConnection.connect(self._database_url, row_factory=dict_row),
        )
        async with conn, conn.transaction():
            await self._set_rls_context(conn, tenant_id, acl_groups)
            await conn.execute(
                """
                INSERT INTO exact_cache (
                    tenant_id, acl, acl_groups_hash, snapshot_tag, as_of_key,
                    prompt_version, normalized_query_sha256, model_alias,
                    response_json, expires_at
                ) VALUES (
                    %(tenant_id)s, %(acl)s, %(ahash)s, %(snapshot_tag)s, %(as_of_key)s,
                    %(prompt_version)s, %(qhash)s, %(model_alias)s,
                    %(response_json)s, NOW() + make_interval(secs => %(ttl_seconds)s)
                )
                ON CONFLICT (
                    tenant_id, acl_groups_hash, snapshot_tag, as_of_key,
                    prompt_version, normalized_query_sha256, model_alias
                ) DO UPDATE SET
                    response_json = EXCLUDED.response_json,
                    expires_at = EXCLUDED.expires_at
                """,
                {
                    "tenant_id": tenant_id,
                    "acl": list(acl_groups),
                    "ahash": ahash,
                    "snapshot_tag": snapshot_tag,
                    "as_of_key": as_of.isoformat(),
                    "prompt_version": prompt_version,
                    "qhash": qhash,
                    "model_alias": model_alias,
                    "response_json": Jsonb(response_json),
                    "ttl_seconds": ttl_seconds,
                },
            )

    async def ping(self) -> bool:
        """Verify PostgreSQL connectivity and applied schema tables."""
        try:
            conn = cast(
                psycopg.AsyncConnection[dict[str, Any]],
                await psycopg.AsyncConnection.connect(self._database_url, connect_timeout=3, row_factory=dict_row),
            )
            async with conn:
                cur = await conn.execute("SELECT to_regclass('public.clause_versions') AS reg")
                row = await cur.fetchone()
                return row is not None and row.get("reg") is not None
        except Exception:
            return False


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass(slots=True)
class InMemoryClauseRecord:
    """In-memory clause record mirroring the PostgreSQL schema for offline tests & demos."""

    clause_version_id: str
    clause_id: str
    doc_id: str
    doc_title: str
    issuer: str
    official_ref: str
    version: date
    effective_from: date
    superseded_on: date | None
    applies_to: tuple[str, ...]
    heading_path: tuple[str, ...]
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    text: str
    text_sha256: str
    official_refs: tuple[str, ...]
    link_only: bool
    source_url: str
    tenant_id: str
    acl: tuple[str, ...]
    classification: str
    snapshot_tag: str
    embedding: list[float] = field(default_factory=list)
    contextual_embedding: list[float] = field(default_factory=list)


def format_contextual_clause_text(
    *,
    doc_title: str,
    official_ref: str,
    issuer: str,
    effective_from: str,
    applies_to: tuple[str, ...] | list[str],
    heading_path: tuple[str, ...] | list[str],
    text: str,
) -> str:
    """Build Anthropic-style contextualized chunk text prepending document/entity headers."""
    entities = ", ".join(applies_to)
    section = " > ".join(heading_path)
    return (
        f"[Document: {doc_title} | Ref: {official_ref} | Issuer: {issuer} | "
        f"Effective: {effective_from} | Entities: {entities} | Section: {section}]\n{text}"
    )


def contextualize_clause_text(c: InMemoryClauseRecord) -> str:
    """Build Anthropic-style contextualized chunk text from an InMemoryClauseRecord."""
    return format_contextual_clause_text(
        doc_title=c.doc_title,
        official_ref=c.official_ref,
        issuer=c.issuer,
        effective_from=c.effective_from.isoformat(),
        applies_to=c.applies_to,
        heading_path=c.heading_path,
        text=c.text,
    )


@dataclass(slots=True)
class InMemoryLineageRecord:
    """In-memory supersession lineage edge."""

    source_doc_id: str
    target_doc_id: str
    relation_type: str
    effective_from: date
    affected_clauses: tuple[str, ...]
    evidence_note: str
    snapshot_tag: str
    tenant_id: str
    acl: tuple[str, ...]


class InMemoryCorpusStore:
    """Deterministic offline store enforcing identical RLS, asOf, and RRF semantics."""

    def __init__(
        self,
        clauses: list[InMemoryClauseRecord],
        lineage: list[InMemoryLineageRecord],
        *,
        snapshot_tag: str = "corpus-fixture-v2",
    ) -> None:
        self._clauses = clauses
        self._lineage = lineage
        self._snapshot_tag = snapshot_tag
        self._exact_cache: dict[tuple[str, str, str, str, str, str, str], dict[str, Any]] = {}
        self._df: dict[str, int] = {}
        self._lower_text: list[str] = []
        self._lower_hyb: list[str] = []
        self._lower_ctx: list[str] = []
        self._tf_text: list[dict[str, int]] = []
        self._tf_hyb: list[dict[str, int]] = []
        self._tf_ctx: list[dict[str, int]] = []
        self._dl_text: list[int] = []
        self._dl_hyb: list[int] = []
        self._dl_ctx: list[int] = []
        self._idref_keys: list[frozenset[str]] = []

        def _count_tokens(text: str) -> tuple[dict[str, int], int]:
            toks = re.findall(r"[\w\u0900-\u097F]+", text)
            tf: dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            return tf, max(1, len(toks))

        total_len = 0
        for c in clauses:
            t_low = c.text.lower()
            h_low = f"{c.clause_id} {' '.join(c.heading_path)} {c.text}".lower()
            ctx_low = contextualize_clause_text(c).lower()
            self._lower_text.append(t_low)
            self._lower_hyb.append(h_low)
            self._lower_ctx.append(ctx_low)

            tf_t, dl_t = _count_tokens(t_low)
            tf_h, dl_h = _count_tokens(h_low)
            tf_c, dl_c = _count_tokens(ctx_low)
            self._tf_text.append(tf_t)
            self._tf_hyb.append(tf_h)
            self._tf_ctx.append(tf_c)
            self._dl_text.append(dl_t)
            self._dl_hyb.append(dl_h)
            self._dl_ctx.append(dl_c)

            self._idref_keys.append(
                frozenset(
                    {
                        c.clause_id.lower(),
                        c.doc_id.lower(),
                        c.official_ref.lower(),
                        *(r.lower() for r in c.official_refs),
                    }
                )
            )
            total_len += max(1, len(c.text.split()))
            for tok in tf_t:
                if len(tok) > 1:
                    self._df[tok] = self._df.get(tok, 0) + 1
        self._avg_dl = total_len / max(1, len(clauses))

        raw_dim = next((len(c.embedding) for c in clauses if c.embedding), 0)
        ctx_dim = next(
            (
                len(c.contextual_embedding or c.embedding)
                for c in clauses
                if (c.contextual_embedding or c.embedding)
            ),
            0,
        )
        self._raw_emb_norm: np.ndarray | None = None
        self._raw_has_vec: list[bool] = [False] * len(clauses)
        if raw_dim > 0:
            raw_mat = np.zeros((len(clauses), raw_dim), dtype=np.float64)
            for i, c in enumerate(clauses):
                if c.embedding and len(c.embedding) == raw_dim:
                    arr = np.asarray(c.embedding, dtype=np.float64)
                    nrm = float(np.linalg.norm(arr))
                    if nrm > 0.0:
                        raw_mat[i] = arr / nrm
                        self._raw_has_vec[i] = True
            self._raw_emb_norm = raw_mat

        self._ctx_emb_norm: np.ndarray | None = None
        self._ctx_has_vec: list[bool] = [False] * len(clauses)
        if ctx_dim > 0:
            ctx_mat = np.zeros((len(clauses), ctx_dim), dtype=np.float64)
            for i, c in enumerate(clauses):
                vec = c.contextual_embedding or c.embedding
                if vec and len(vec) == ctx_dim:
                    arr = np.asarray(vec, dtype=np.float64)
                    nrm = float(np.linalg.norm(arr))
                    if nrm > 0.0:
                        ctx_mat[i] = arr / nrm
                        self._ctx_has_vec[i] = True
            self._ctx_emb_norm = ctx_mat

    @staticmethod
    def _visible(row_tenant: str, row_acl: tuple[str, ...], tenant_id: str, acl: tuple[str, ...]) -> bool:
        if not tenant_id:
            return False
        if row_tenant == "public" and "public" in row_acl:
            return True
        return row_tenant == tenant_id and bool(set(row_acl) & set(acl))

    @staticmethod
    def _in_force(effective_from: date, superseded_on: date | None, as_of: date) -> bool:
        if as_of < effective_from:
            return False
        return not (superseded_on is not None and as_of >= superseded_on)

    async def search_hybrid(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        query_text: str,
        query_vector: list[float] | None,
        as_of: date,
        top_k: int = 20,
        applies_to: str | None = None,
        include_superseded: bool = False,
        exclude_doc_ids: tuple[str, ...] = (),
        exclude_clause_ids: tuple[str, ...] = (),
        snapshot_tag: str | None = None,
        mode: str = "hybrid",
        lexical_scoring: str | None = None,
        contextual: bool = False,
    ) -> list[ClauseCandidate]:
        eligible_idx: list[int] = []
        eligible: list[InMemoryClauseRecord] = []
        for idx, c in enumerate(self._clauses):
            if not self._visible(c.tenant_id, c.acl, tenant_id, acl_groups):
                continue
            if not include_superseded and not self._in_force(c.effective_from, c.superseded_on, as_of):
                continue
            if applies_to and applies_to not in c.applies_to:
                continue
            if c.doc_id in exclude_doc_ids or c.clause_id in exclude_clause_ids:
                continue
            eligible_idx.append(idx)
            eligible.append(c)

        use_bm25 = (lexical_scoring or "").lower() in {"bm25", "pg_textsearch"}
        q_tokens = [t for t in re.findall(r"[\w\u0900-\u097F]+", query_text.lower()) if len(t) > 1]
        uniq_q_tokens = list(dict.fromkeys(q_tokens))
        lex_ranked: list[tuple[float, InMemoryClauseRecord]] = []
        n_docs = max(1, len(self._clauses))
        if mode in {"hybrid", "lexical"} and q_tokens:
            k1 = 1.2
            b = 0.75
            if contextual:
                hay_strs, tf_maps, dls = self._lower_ctx, self._tf_ctx, self._dl_ctx
            elif mode == "lexical":
                hay_strs, tf_maps, dls = self._lower_text, self._tf_text, self._dl_text
            else:
                hay_strs, tf_maps, dls = self._lower_hyb, self._tf_hyb, self._dl_hyb

            idf_cache = {
                tok: math.log(1.0 + (n_docs - self._df.get(tok, 1) + 0.5) / (self._df.get(tok, 1) + 0.5))
                for tok in uniq_q_tokens
            }
            for idx, c in zip(eligible_idx, eligible, strict=True):
                dl = dls[idx]
                if use_bm25:
                    tf_map = tf_maps[idx]
                    score = 0.0
                    dl_factor = k1 * (1.0 - b + b * (dl / max(1.0, self._avg_dl)))
                    for tok in uniq_q_tokens:
                        tf = tf_map.get(tok, 0)
                        if tf > 0:
                            score += idf_cache[tok] * ((tf * (k1 + 1.0)) / max(1e-9, tf + dl_factor))
                    if score > 0.0:
                        lex_ranked.append((score, c))
                else:
                    hay_str = hay_strs[idx]
                    hits = sum(hay_str.count(tok) for tok in q_tokens)
                    if hits > 0:
                        score = hits / (1.0 + math.log1p(dl))
                        lex_ranked.append((score, c))
            lex_ranked.sort(key=lambda item: (-item[0], -item[1].effective_from.toordinal(), item[1].clause_id))

        dense_ranked: list[tuple[float, InMemoryClauseRecord]] = []
        if mode in {"hybrid", "dense"} and query_vector and eligible_idx:
            emb_mat = self._ctx_emb_norm if contextual else self._raw_emb_norm
            has_vec = self._ctx_has_vec if contextual else self._raw_has_vec
            if emb_mat is not None and len(query_vector) == emb_mat.shape[1]:
                q_arr = np.asarray(query_vector, dtype=np.float64)
                q_norm = float(np.linalg.norm(q_arr))
                if q_norm > 0.0:
                    q_unit = q_arr / q_norm
                    vec_indices = [idx for idx in eligible_idx if has_vec[idx]]
                    if vec_indices:
                        sims = (emb_mat[vec_indices] @ q_unit).tolist()
                        dense_ranked = [
                            (float(sim), self._clauses[idx]) for idx, sim in zip(vec_indices, sims, strict=True)
                        ]
            else:
                for c in eligible:
                    vec = (c.contextual_embedding or c.embedding) if contextual else c.embedding
                    if vec:
                        dense_ranked.append((_cosine_sim(query_vector, vec), c))
            dense_ranked.sort(key=lambda item: (-item[0], -item[1].effective_from.toordinal(), item[1].clause_id))

        refs = {r.lower() for r in extract_regulatory_refs(query_text)}
        id_ranked: list[InMemoryClauseRecord] = []
        if mode in {"hybrid", "idref"} and refs:
            for idx, c in zip(eligible_idx, eligible, strict=True):
                if refs & self._idref_keys[idx]:
                    id_ranked.append(c)
            id_ranked.sort(key=lambda item: (-item.effective_from.toordinal(), item.clause_id))

        lex_pos = {rec.clause_version_id: idx + 1 for idx, (_, rec) in enumerate(lex_ranked[:60])}
        dense_pos = {rec.clause_version_id: idx + 1 for idx, (_, rec) in enumerate(dense_ranked[:60])}
        id_pos = {rec.clause_version_id: idx + 1 for idx, rec in enumerate(id_ranked[:60])}

        by_id = {c.clause_version_id: c for c in eligible}
        union_ids = set(lex_pos) | set(dense_pos) | set(id_pos)
        scored: list[ClauseCandidate] = []
        snap = snapshot_tag or self._snapshot_tag
        for cid in union_ids:
            c = by_id[cid]
            lr = lex_pos.get(cid)
            dr = dense_pos.get(cid)
            ir = id_pos.get(cid)
            rrf = (
                (1.0 / (60.0 + lr) if lr is not None else 0.0)
                + (1.0 / (60.0 + dr) if dr is not None else 0.0)
                + (1.5 / (60.0 + ir) if ir is not None else 0.0)
            )
            scored.append(
                ClauseCandidate(
                    clause_version_id=c.clause_version_id,
                    clause_id=c.clause_id,
                    doc_id=c.doc_id,
                    doc_title=c.doc_title,
                    issuer=c.issuer,
                    official_ref=c.official_ref,
                    version=c.version,
                    effective_from=c.effective_from,
                    superseded_on=c.superseded_on,
                    applies_to=c.applies_to,
                    heading_path=c.heading_path,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    char_start=c.char_start,
                    char_end=c.char_end,
                    text=c.text,
                    text_sha256=c.text_sha256,
                    link_only=c.link_only,
                    source_url=c.source_url,
                    tenant_id=c.tenant_id,
                    classification=c.classification,
                    rrf_score=rrf,
                    lex_rank=lr,
                    dense_rank=dr,
                    id_rank=ir,
                    snapshot_tag=snap,
                )
            )
        scored.sort(key=lambda item: (-item.rrf_score, -item.effective_from.toordinal(), item.clause_id))
        return scored[:top_k]

    async def get_passage(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        passage_id: str,
        as_of: date,
        snapshot_tag: str | None = None,
    ) -> tuple[ClauseCandidate | None, list[LineageChange]]:
        snap = snapshot_tag or self._snapshot_tag
        matches = [
            c
            for c in self._clauses
            if self._visible(c.tenant_id, c.acl, tenant_id, acl_groups)
            and (c.clause_id == passage_id or c.clause_version_id == passage_id)
            and self._in_force(c.effective_from, c.superseded_on, as_of)
        ]
        if not matches:
            return None, []
        matches.sort(key=lambda c: c.effective_from, reverse=True)
        c = matches[0]
        candidate = ClauseCandidate(
            clause_version_id=c.clause_version_id,
            clause_id=c.clause_id,
            doc_id=c.doc_id,
            doc_title=c.doc_title,
            issuer=c.issuer,
            official_ref=c.official_ref,
            version=c.version,
            effective_from=c.effective_from,
            superseded_on=c.superseded_on,
            applies_to=c.applies_to,
            heading_path=c.heading_path,
            page_start=c.page_start,
            page_end=c.page_end,
            char_start=c.char_start,
            char_end=c.char_end,
            text=c.text,
            text_sha256=c.text_sha256,
            link_only=c.link_only,
            source_url=c.source_url,
            tenant_id=c.tenant_id,
            classification=c.classification,
            rrf_score=1.0,
            snapshot_tag=snap,
        )
        changes = [
            LineageChange(
                source_doc_id=edge.source_doc_id,
                target_doc_id=edge.target_doc_id,
                relation_type=edge.relation_type,
                effective_from=edge.effective_from,
                affected_clauses=edge.affected_clauses,
                evidence_note=edge.evidence_note,
                snapshot_tag=edge.snapshot_tag,
            )
            for edge in self._lineage
            if self._visible(edge.tenant_id, edge.acl, tenant_id, acl_groups)
            and (edge.source_doc_id == c.doc_id or edge.target_doc_id == c.doc_id)
        ]
        return candidate, changes

    async def list_changes(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        since_date: date,
    ) -> list[LineageChange]:
        return sorted(
            [
                LineageChange(
                    source_doc_id=edge.source_doc_id,
                    target_doc_id=edge.target_doc_id,
                    relation_type=edge.relation_type,
                    effective_from=edge.effective_from,
                    affected_clauses=edge.affected_clauses,
                    evidence_note=edge.evidence_note,
                    snapshot_tag=edge.snapshot_tag,
                )
                for edge in self._lineage
                if self._visible(edge.tenant_id, edge.acl, tenant_id, acl_groups)
                and edge.effective_from >= since_date
            ],
            key=lambda item: item.effective_from,
            reverse=True,
        )

    async def get_exact_cache(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        snapshot_tag: str,
        as_of: date,
        prompt_version: str,
        query_text: str,
        model_alias: str,
    ) -> dict[str, Any] | None:
        if not tenant_id:
            return None
        key = (
            tenant_id,
            acl_groups_hash(acl_groups),
            snapshot_tag,
            as_of.isoformat(),
            prompt_version,
            normalize_query_sha256(query_text),
            model_alias,
        )
        entry = self._exact_cache.get(key)
        if entry is None:
            return None
        if float(entry["expires_at"]) <= datetime.now(UTC).timestamp():
            self._exact_cache.pop(key, None)
            return None
        return dict(entry["payload"])

    async def put_exact_cache(
        self,
        *,
        tenant_id: str,
        acl_groups: tuple[str, ...],
        snapshot_tag: str,
        as_of: date,
        prompt_version: str,
        query_text: str,
        model_alias: str,
        response_json: dict[str, Any],
        ttl_seconds: int = 3600,
    ) -> None:
        if not tenant_id:
            return
        key = (
            tenant_id,
            acl_groups_hash(acl_groups),
            snapshot_tag,
            as_of.isoformat(),
            prompt_version,
            normalize_query_sha256(query_text),
            model_alias,
        )
        self._exact_cache[key] = {
            "payload": dict(response_json),
            "expires_at": datetime.now(UTC).timestamp() + ttl_seconds,
        }

    async def ping(self) -> bool:
        """Return readiness for the in-memory fixture store."""
        return True
