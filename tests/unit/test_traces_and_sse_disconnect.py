"""Tests for SSE disconnect stream cancellation and sanitized C6 OTel trace generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from citeright.api.schemas import AnswerRequest
from citeright.auth.oauth import Principal
from citeright.config import REPO_ROOT, Settings
from citeright.ingest.fixtures import load_inmemory_fixture_store
from citeright.llm import ModelRouter
from citeright.rag.service import CiteRightService
from citeright.telemetry import JsonListSpanExporter, TelemetryManager


@pytest.mark.anyio
async def test_sse_stream_stops_on_client_disconnect(tmp_path: Path) -> None:
    trace_out = tmp_path / "trace.json"
    exporter = JsonListSpanExporter(output_path=trace_out)
    telemetry = TelemetryManager(capture_content=False, json_exporter=exporter)
    cfg = Settings()
    service = CiteRightService(
        store=load_inmemory_fixture_store(cfg.snapshot_tag),
        router=ModelRouter(telemetry=telemetry, offline_mode=True),
        settings=cfg,
    )
    principal = Principal(
        sub="sse-test",
        iss=cfg.oauth_issuer,
        aud=cfg.oauth_audience,
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        scopes=("citeright:read",),
    )

    calls = 0

    async def disconnect_after_start() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    events = [
        ev
        async for ev in service.stream_answer_events(
            principal,
            AnswerRequest(question="Under clause 18.b what is the V-CIP retention?"),
            is_disconnected=disconnect_after_start,
        )
    ]
    assert len(events) == 1
    assert events[0].type == "run.started"


@pytest.mark.anyio
async def test_sanitized_c6_trace_fixture_export() -> None:
    trace_path = REPO_ROOT / "docs/traces/sample_trace.json"
    exporter = JsonListSpanExporter(output_path=trace_path)
    telemetry = TelemetryManager(capture_content=False, json_exporter=exporter)
    cfg = Settings()
    service = CiteRightService(
        store=load_inmemory_fixture_store(cfg.snapshot_tag),
        router=ModelRouter(telemetry=telemetry, offline_mode=True),
        settings=cfg,
    )
    principal = Principal(
        sub="trace-fixture-user",
        iss=cfg.oauth_issuer,
        aud=cfg.oauth_audience,
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        scopes=("citeright:read",),
    )
    await service.answer(
        principal,
        AnswerRequest(question="Under clause 18.b what is the V-CIP retention?"),
    )
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    assert len(data) >= 1
    attrs = data[-1]["attributes"]
    assert "gen_ai.provider.name" in attrs
    assert "app.cost_inr" in attrs
    assert "gen_ai.input.messages" not in attrs
    assert "gen_ai.output.messages" not in attrs
