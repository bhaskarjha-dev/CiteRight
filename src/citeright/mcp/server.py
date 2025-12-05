"""MCP server implementing the 2024-11-05 HTTP+SSE transport specification."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import date
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, format_sse_event

from citeright.db.retrieval import CorpusStore

MCP_PROTOCOL_VERSION = "2024-11-05"


def mount_sse_mcp(app: FastAPI, store: CorpusStore, *, snapshot_tag: str) -> None:
    """Mount session-based /sse and /messages endpoints following MCP 2024-11-05."""
    sessions: dict[str, tuple[str, tuple[str, ...]]] = {}

    @app.get("/sse")
    async def mcp_sse_stream(
        x_citeright_tenant: str | None = Header(default=None),
        x_citeright_groups: str = Header(default=""),
    ) -> EventSourceResponse:
        if not x_citeright_tenant:
            raise HTTPException(status_code=401, detail="X-CiteRight-Tenant required for SSE session")
        session_id = uuid.uuid4().hex
        groups = tuple(g.strip() for g in x_citeright_groups.split(",") if g.strip())
        sessions[session_id] = (x_citeright_tenant, groups)

        async def _events() -> Any:
            yield format_sse_event(
                event="endpoint",
                data_str=f"/messages?session_id={session_id}",
            )
            await asyncio.sleep(0)

        return EventSourceResponse(_events())

    @app.post("/messages")
    async def mcp_post_message(
        request: Request,
        session_id: str = Query(...),
    ) -> JSONResponse:
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="Unknown MCP SSE session_id")
        tenant_id, acl_groups = sessions[session_id]
        payload = await request.json()
        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params") or {}

        if method == "initialize":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "CiteRight", "version": "0.1.0"},
                    },
                }
            )

        if method == "tools/list":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {"name": "search_circulars", "description": "Search RBI/SEBI circulars as of date"},
                            {"name": "get_passage", "description": "Fetch authorized passage by clause_id"},
                        ]
                    },
                }
            )

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments") or {}
            if tool_name == "search_circulars":
                as_of = date.fromisoformat(args["as_of"]) if args.get("as_of") else date.today()
                hits = await store.search_hybrid(
                    tenant_id=tenant_id,
                    acl_groups=acl_groups,
                    query_text=str(args["query"]),
                    query_vector=None,
                    as_of=as_of,
                    top_k=int(args.get("top_k", 5)),
                    applies_to=args.get("applies_to"),
                    snapshot_tag=args.get("snapshot_tag") or snapshot_tag,
                    mode="lexical",
                )
                out = {
                    "snapshot_tag": snapshot_tag,
                    "results": [
                        {
                            "doc_id": c.doc_id,
                            "clause_id": c.clause_id,
                            "snippet": f"Citation-only link: {c.source_url}" if c.link_only else c.text[:400],
                        }
                        for c in hits
                    ],
                }
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(out)}]},
                    }
                )

            if tool_name == "get_passage":
                as_of = date.fromisoformat(args["as_of"]) if args.get("as_of") else date.today()
                cand, _lineage = await store.get_passage(
                    tenant_id=tenant_id,
                    acl_groups=acl_groups,
                    passage_id=str(args["passage_id"]),
                    as_of=as_of,
                    snapshot_tag=args.get("snapshot_tag"),
                )
                if cand is None:
                    out_p: dict[str, Any] = {"error": "not_found", "passage_id": str(args["passage_id"])}
                else:
                    out_p = {
                        "doc_id": cand.doc_id,
                        "clause_id": cand.clause_id,
                        "text": f"Citation-only link: {cand.source_url}" if cand.link_only else cand.text,
                    }
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(out_p)}]},
                    }
                )

        raise HTTPException(status_code=400, detail=f"Unsupported MCP method: {method}")
