"""FastAPI HTTP/SSE application (C3) mounting stateless OAuth 2.1 /mcp resource server."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, format_sse_event
from mcp.server.transport_security import TransportSecuritySettings

from citeright.api.schemas import AnswerRequest, AnswerResponse, ChangesResponse, SearchRequest, SearchResponse
from citeright.auth.oauth import (
    AuthError,
    OAuth21Verifier,
    Principal,
    build_protected_resource_metadata,
)
from citeright.config import Settings
from citeright.db.retrieval import CorpusStore, PostgresCorpusStore
from citeright.ingest.fixtures import load_inmemory_fixture_store
from citeright.llm import ModelRouter
from citeright.mcp.server import create_mcp_server
from citeright.rag.service import CiteRightService
from citeright.telemetry import TelemetryManager


def create_app(
    *,
    settings: Settings | None = None,
    store: CorpusStore | None = None,
    router: ModelRouter | None = None,
    verifier: OAuth21Verifier | None = None,
    offline_mode: bool = False,
) -> FastAPI:
    """Create FastAPI OpenAPI 3.1 service with /v1/* routes and stateless /mcp mount."""
    cfg = settings or Settings()
    telemetry = TelemetryManager(
        capture_content=cfg.trace_log_content,
        otlp_endpoint=cfg.otlp_endpoint,
    )
    active_store: CorpusStore = store or (
        load_inmemory_fixture_store(cfg.snapshot_tag)
        if offline_mode or cfg.database_url.startswith("memory://")
        else PostgresCorpusStore(
            cfg.database_url,
            lexical_backend=cfg.lexical_backend,
            default_snapshot_tag=cfg.snapshot_tag,
        )
    )
    active_router = router or ModelRouter(telemetry=telemetry, offline_mode=offline_mode)
    active_verifier = verifier or OAuth21Verifier(
        auth_mode=cfg.auth_mode,
        expected_issuer=cfg.oauth_issuer,
        expected_audience=cfg.oauth_audience,
        jwks_url=cfg.oauth_jwks_url,
    )
    service = CiteRightService(store=active_store, router=active_router, settings=cfg)

    mcp_server = create_mcp_server(
        service=service,
        verifier=active_verifier,
        issuer_url=cfg.oauth_issuer,
        resource_server_url=cfg.oauth_protected_resource_url,
    )
    parsed_res = urlparse(cfg.oauth_protected_resource_url)
    allowed_hosts = ["127.0.0.1:*", "localhost:*", "citeright.test", "testserver"]
    if cfg.auth_mode == "iap":
        allowed_hosts.append("*.run.app")
    for host in cfg.allowed_hosts:
        if host not in allowed_hosts:
            allowed_hosts.append(host)
    if parsed_res.netloc and parsed_res.netloc not in allowed_hosts:
        allowed_hosts.append(parsed_res.netloc)

    mcp_http_app = mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=[],
        ),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(
        title="CiteRight API",
        version="0.1.0",
        description="Temporal and permission-aware RAG service over Indian financial regulation.",
        lifespan=lifespan,
    )
    app.openapi_version = "3.1.0"

    app.state.service = service
    app.state.verifier = active_verifier
    app.state.telemetry = telemetry

    async def require_principal(request: Request) -> Principal:
        try:
            return active_verifier.verify_headers(dict(request.headers))
        except AuthError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": exc.code, "message": exc.message},
                headers={
                    "WWW-Authenticate": (
                        f'Bearer resource_metadata="{cfg.oauth_protected_resource_url}/.well-known/oauth-protected-resource"'
                    )
                },
            ) from exc

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, str]:
        if not await active_store.ping():
            raise HTTPException(status_code=503, detail="database unavailable")
        return {"status": "ready", "snapshot_tag": cfg.snapshot_tag}

    @app.get("/.well-known/oauth-protected-resource")
    @app.get("/.well-known/oauth-protected-resource/mcp")
    async def oauth_protected_resource() -> JSONResponse:
        return JSONResponse(
            build_protected_resource_metadata(
                resource_url=cfg.oauth_protected_resource_url,
                issuer_url=cfg.oauth_issuer,
            )
        )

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
                async for env in service.stream_answer_events(
                    principal,
                    body,
                    is_disconnected=request.is_disconnected,
                ):
                    yield format_sse_event(
                        event=env.type,
                        id=str(env.seq),
                        data_str=env.model_dump_json(),
                    )

            return EventSourceResponse(event_gen())
        return await service.answer(principal, body)

    @app.get("/v1/changes", response_model=ChangesResponse)
    async def get_changes(
        principal: Annotated[Principal, Depends(require_principal)],
        since: str = Query(default="2020-01-01"),
    ) -> ChangesResponse:
        return await service.list_changes(principal, since)

    app.mount("/", mcp_http_app)
    return app
