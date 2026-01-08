"""Unit tests for custom SDK router (zero LiteLLM), cost model, C6 telemetry, and stats."""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock

import pytest
from opentelemetry import baggage, context
from pydantic import BaseModel

from citeright.config import load_price_table
from citeright.llm import ModelRouter
from citeright.telemetry import JsonListSpanExporter, TelemetryManager


class _DummyOut(BaseModel):
    answer: str


def test_zero_litellm_and_prices_under_budget() -> None:
    assert "litellm" not in sys.modules
    prices = load_price_table()
    usd, inr = prices.compute_cost("gemini-2.5-flash", 1800, 900, 180)
    assert usd > 0
    assert inr < 0.50

    assert prices.effective_date == '2025-11-01'


@pytest.mark.anyio
async def test_model_router_fallback_and_sanitized_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = JsonListSpanExporter()
    telemetry = TelemetryManager(capture_content=False, json_exporter=exporter)
    router = ModelRouter(telemetry=telemetry, offline_mode=False)

    mock_call = AsyncMock(
        side_effect=[
            RuntimeError("primary 429"),
            RuntimeError("primary 429 retry 1"),
            RuntimeError("primary 429 retry 2"),
            ('{"answer": "grounded response"}', 500, 200, 50),
        ]
    )
    monkeypatch.setattr(ModelRouter, "_call_endpoint", mock_call)

    token = context.attach(baggage.set_baggage("app.eval.case_id", "cr-test-001"))
    try:
        parsed, res = await router.generate_structured(
            alias="chat-default",
            system_prompt="Secret prompt must stay out of spans",
            user_prompt="Sensitive user prompt text",
            response_schema=_DummyOut,
            tenant_id="tenant_a",
            run_id="run-123",
            max_retries=2,
        )
    finally:
        context.detach(token)

    assert parsed.answer == "grounded response"
    assert res.resolved_model == "llama-3.3-70b-versatile"
    assert res.cost_inr > 0
    assert len(exporter.spans) >= 1
    last_attrs = exporter.spans[-1]["attributes"]
    assert last_attrs["gen_ai.provider.name"] == "google"
    assert last_attrs["gen_ai.response.model"] == "llama-3.3-70b-versatile"
    assert last_attrs["app.eval.case_id"] == "cr-test-001"
    assert "gen_ai.input.messages" not in last_attrs
    assert "gen_ai.output.messages" not in last_attrs
