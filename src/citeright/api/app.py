"""FastAPI retrieval service with HTTP+SSE MCP transport (2024-11-05 spec)."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException

from citeright.api.schemas import SearchRequest, SearchResponse, SearchResultItem, PassageSpan
from citeright.config import Settings
from citeright.db.retrieval import CorpusStore, PostgresCorpusStore
from citeright.ingest.fixtures import load_inmemory_fixture_store
from citeright.mcp.server import mount_sse_mcp


def create_app(
    *,
    settings: Settings | None = None,
    store: CorpusStore | None = None,
    offline_mode: bool = False,
) -> FastAPI:
    """Create FastAPI app with /v1/search and MCP 2024-11-05 HTTP+SSE transport."""
    cfg = settings or Settings()
    active_store: CorpusStore = store or (
        load_inmemory_fixture_store(cfg.snapshot_tag)
        if offline_mode or cfg.database_url.startswith("memory://")
        else PostgresCorpusStore(
            cfg.database_url,
            lexical_backend=cfg.lexical_backend,
            default_snapshot_tag=cfg.snapshot_tag,
        )
    )

    app = FastAPI(
        title="CiteRight API",
        version="0.1.0",
        description="Temporal and permission-aware regulatory retrieval service.",
    )
    app.openapi_version = "3.1.0"
    app.state.store = active_store

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, str]:
        return {"status": "ready", "snapshot_tag": cfg.snapshot_tag}

    @app.post("/v1/search", response_model=SearchResponse)
    async def post_search(
        body: SearchRequest,
        x_citeright_tenant: Annotated[str | None, Header()] = None,
        x_citeright_groups: Annotated[str, Header()] = "",
    ) -> SearchResponse:
        if not x_citeright_tenant:
            raise HTTPException(status_code=401, detail="X-CiteRight-Tenant header required")
        groups = tuple(g.strip() for g in x_citeright_groups.split(",") if g.strip())
        as_of = body.as_of or date.today()
        snap = body.snapshot_tag or cfg.snapshot_tag
        candidates = await active_store.search_hybrid(
            tenant_id=x_citeright_tenant,
            acl_groups=groups,
            query_text=body.query,
            query_vector=None,
            as_of=as_of,
            top_k=body.top_k,
            applies_to=body.applies_to,
            include_superseded=body.include_superseded,
            exclude_doc_ids=tuple(body.exclude_doc_ids),
            exclude_clause_ids=tuple(body.exclude_clause_ids),
            snapshot_tag=snap,
            mode="lexical",
        )
        items = [
            SearchResultItem(
                doc_id=c.doc_id,
                clause_id=c.clause_id,
                version=c.version,
                applies_to=list(c.applies_to),
                span=PassageSpan(
                    page_start=c.page_start,
                    page_end=c.page_end,
                    char_start=c.char_start,
                    char_end=c.char_end,
                ),
                score=float(c.rrf_score),
                snippet=(f"Citation-only link: {c.source_url}" if c.link_only else c.text[:400]),
                link_url=c.source_url,
                link_only=c.link_only,
            )
            for c in candidates
        ]
        return SearchResponse(snapshot_tag=snap, trace_id=uuid.uuid4().hex, results=items)

    mount_sse_mcp(app, active_store, snapshot_tag=cfg.snapshot_tag)
    return app
