"""FastAPI HTTP/SSE application with MCP 2024-11-05 HTTP+SSE endpoints."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.sse import EventSourceResponse, format_sse_event

from fastapi import Query
from citeright.api.schemas import AnswerRequest, AnswerResponse, ChangesResponse, SearchRequest, SearchResponse
from citeright.auth.oauth import Principal
from citeright.config import Settings
from citeright.db.retrieval import CorpusStore, PostgresCorpusStore
from citeright.ingest.fixtures import load_inmemory_fixture_store
from citeright.llm import ModelRouter
from citeright.mcp.server import mount_sse_mcp
from citeright.rag.service import CiteRightService
from citeright.telemetry import TelemetryManager


def create_app(
    *,
    settings: Settings | None = None,
    store: CorpusStore | None = None,
    router: ModelRouter | None = None,
    offline_mode: bool = False,
) -> FastAPI:
    cfg = settings or Settings()
    telemetry = TelemetryManager(capture_content=cfg.trace_log_content, otlp_endpoint=cfg.otlp_endpoint)
    active_store: CorpusStore = store or (
        load_inmemory_fixture_store(cfg.snapshot_tag)
        if offline_mode or cfg.database_url.startswith("memory://")
        else PostgresCorpusStore(cfg.database_url, lexical_backend=cfg.lexical_backend, default_snapshot_tag=cfg.snapshot_tag)
    )
    active_router = router or ModelRouter(telemetry=telemetry, offline_mode=offline_mode)
    service = CiteRightService(store=active_store, router=active_router, settings=cfg)

    app = FastAPI(title="CiteRight API", version="0.1.0")
    app.openapi_version = "3.1.0"
    app.state.service = service
    app.state.telemetry = telemetry

    async def require_principal(
        x_citeright_tenant: Annotated[str | None, Header()] = None,
        x_citeright_groups: Annotated[str, Header()] = "",
    ) -> Principal:
        if not x_citeright_tenant:
            raise HTTPException(status_code=401, detail="X-CiteRight-Tenant header required")
        groups = tuple(g.strip() for g in x_citeright_groups.split(",") if g.strip())
        return Principal(
            sub=f"hdr-{x_citeright_tenant}",
            iss=cfg.oauth_issuer,
            aud=cfg.oauth_audience,
            tenant_id=x_citeright_tenant,
            acl_groups=groups,
            scopes=("citeright:read",),
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, str]:
        return {"status": "ready", "snapshot_tag": cfg.snapshot_tag}

    @app.post("/v1/search", response_model=SearchResponse)
    async def post_search(
        body: SearchRequest,
        principal: Annotated[Principal, Depends(require_principal)],
    ) -> SearchResponse:
        return await service.search(principal, body)

    @app.post("/v1/answer", response_model=AnswerResponse)
    async def post_answer(
        body: AnswerRequest,
        request: Request,
        principal: Annotated[Principal, Depends(require_principal)],
    ) -> Any:
        if body.stream:
            async def event_gen() -> AsyncGenerator[bytes]:
                async for env in service.stream_answer_events(principal, body, is_disconnected=request.is_disconnected):
                    yield format_sse_event(event=env.type, id=str(env.seq), data_str=env.model_dump_json())

            return EventSourceResponse(event_gen())
        return await service.answer(principal, body)

    @app.get("/v1/changes", response_model=ChangesResponse)
    async def get_changes(
        principal: Annotated[Principal, Depends(require_principal)],
        since: str = Query(default="2020-01-01"),
    ) -> ChangesResponse:
        return await service.list_changes(principal, since)

    mount_sse_mcp(app, active_store, snapshot_tag=cfg.snapshot_tag)
    return app
