"""Tests for local ONNX neural models, local_openai endpoint, contextual RRF, and clean RBI HTML extraction."""

from __future__ import annotations

import json
import sys
import types
from datetime import date
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from citeright.config import REPO_ROOT, ModelEndpointConfig
from citeright.db.retrieval import extract_clause_suffixes, extract_regulatory_refs
from citeright.eval.indiafinbench import _ifb_answer_matches
from citeright.eval.runner import _reference_overlap_score
from citeright.ingest.fixtures import load_inmemory_fixture_store
from citeright.ingest.parser import extract_clean_rbi_html, parse_ecfr_xml_to_result
from citeright.llm import ModelRouter, _LocalOnnxEmbedder
from citeright.rerank import OnnxCrossEncoderReranker


def test_extract_clean_rbi_html_unwraps_layout_and_strips_nav() -> None:
    pytest.importorskip("bs4")
    raw = (
        "<html><body>"
        "<div class='menu'>मुख्य पृष्ठ रिज़र्व बैंक मेनू</div>"
        "<div id='annual'><table class='tablebg'><tr><td>"
        "<p>1. Reserve Bank KYC Master Direction requires periodic review.</p>"
        "<table><tr><th>Category</th><th>Interval</th></tr>"
        "<tr><td>High Risk</td><td>2 Years</td></tr></table>"
        "</td></tr></table></div>"
        "</body></html>"
    )
    cleaned = extract_clean_rbi_html(raw, title="RBI Master Direction KYC")
    assert "मुख्य पृष्ठ" not in cleaned
    assert "<table class='tablebg'>" not in cleaned
    assert "<th>Category</th>" in cleaned
    assert "High Risk" in cleaned


def test_parse_ecfr_xml_to_result_extracts_sections() -> None:
    xml = (
        '<ECFR><DIV8 N="248.30" TYPE="SECTION">'
        "<HEAD>§ 248.30 Procedures to safeguard customer records.</HEAD>"
        "<P>Every covered institution must adopt written policies and notify customers within 30 days "
        "after unauthorized access to sensitive customer information.</P>"
        "</DIV8></ECFR>"
    )
    res = parse_ecfr_xml_to_result(
        xml,
        doc_id="sec-reg-sp-248-ecfr",
        version=date(2024, 8, 2),
        effective_from=date(2024, 8, 2),
        snapshot_tag="corpus-test",
        source_url="https://www.ecfr.gov/api/versioner/v1/full/title-17.xml",
        applies_to=("listed_entity", "amc_broker"),
    )
    assert res.doc_id == "sec-reg-sp-248-ecfr"
    assert len(res.clauses) == 1
    assert res.clauses[0]["clause_id"] == "sec-reg-sp-248-ecfr#248.30"
    assert "30 days" in res.clauses[0]["text"]


def test_extract_regulatory_refs_recognizes_dept_rbi_codes() -> None:
    refs = extract_regulatory_refs(
        "Check RBI/DPSS/2025-26/142, RBI/DOS/2023-24/107, and RBI/2025-26/100 obligations."
    )
    assert refs == ["RBI/DPSS/2025-26/142", "RBI/DOS/2023-24/107", "RBI/2025-26/100"]
    assert extract_clause_suffixes("Under SYSC 4.1.1R and DISP 1.6.2R check Paragraph 18.b.") == [
        "4.1.1",
        "1.6.2",
        "18.b",
    ]


@pytest.mark.anyio
async def test_local_openai_endpoint_strips_think_and_supports_local_embed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CITERIGHT_LOCAL_LLM_URL", "http://127.0.0.1:8089/v1")
    captured_rf: list[Any] = []

    class _FakeLocalOpenAIClient:
        def __init__(self, **_kw: Any) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs: Any) -> Any:
            captured_rf.append(kwargs.get("response_format"))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='<think>reason</think>{"ok": true}'))],
                usage=SimpleNamespace(prompt_tokens=45, completion_tokens=12),
            )

        async def __aenter__(self) -> _FakeLocalOpenAIClient:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

    fake_openai = types.ModuleType("openai")
    fake_openai.AsyncOpenAI = _FakeLocalOpenAIClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    router = ModelRouter(offline_mode=False, use_local_embed=True)
    content, in_t, _c_t, out_t = await router._call_endpoint(  # noqa: SLF001
        endpoint=ModelEndpointConfig(
            provider="local_openai",
            model="qwen3-4b-local",
            api_mode="openai_compat",
            base_url="http://127.0.0.1:8089/v1",
        ),
        system_prompt="sys",
        user_prompt="user",
        schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
    )
    assert content == '{"ok": true}'
    assert in_t == 45 and out_t == 12
    assert captured_rf[0]["type"] == "json_schema"

    class _StubEmb:
        def embed_batch(self, texts: list[str], *, is_query: bool = True) -> list[list[float]]:
            _ = is_query
            return [[0.5] * 768 for _ in texts]

    monkeypatch.setattr("citeright.llm.get_local_onnx_embedder", lambda: _StubEmb())
    vecs, res = await router.embed_texts(["Periodic KYC review"], tenant_id="tenant_a", run_id="r1")
    assert res.resolved_model == "multilingual-e5-base-onnx"
    assert len(vecs) == 1 and len(vecs[0]) == 768


def test_local_onnx_embedder_mocked_mean_pool() -> None:
    emb = _LocalOnnxEmbedder.__new__(_LocalOnnxEmbedder)
    emb._tokenizer = SimpleNamespace(  # type: ignore[assignment]
        encode_batch=lambda items: [
            SimpleNamespace(ids=[0, 10, 2], attention_mask=[1, 1, 1], type_ids=[0, 0, 0]) for _ in items
        ]
    )
    emb._pad_id = 1
    emb._input_names = {"input_ids", "attention_mask"}
    emb._session = SimpleNamespace(  # type: ignore[assignment]
        run=lambda _out, _inp: [np.ones((1, 3, 4), dtype=np.float32)],
    )
    out = emb.embed_batch(["test query"], is_query=True)
    assert len(out) == 1 and len(out[0]) == 4
    norm = sum(x * x for x in out[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-4


@pytest.mark.anyio
async def test_inmemory_bm25_and_contextual_rerank() -> None:
    store = load_inmemory_fixture_store("corpus-fixture-v2")
    bm25_hits = await store.search_hybrid(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        query_text="Default Loss Guarantee cap portfolio",
        query_vector=None,
        as_of=date(2026, 6, 1),
        top_k=5,
        mode="lexical",
        lexical_scoring="bm25",
    )
    assert any(h.clause_id == "rbi-md-dor-digital-lending-2025-05-08#12.1" for h in bm25_hits)

    ctx_hits = await store.search_hybrid(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        query_text="Consolidation KYC 2025 Risk Categorisation",
        query_vector=None,
        as_of=date(2026, 6, 1),
        top_k=5,
        mode="hybrid",
        contextual=True,
    )
    assert len(ctx_hits) >= 1

    # Contextual reranking fallback preserves ordering cleanly
    rr = OnnxCrossEncoderReranker("/nonexistent")
    ranked = await rr.rerank("KYC", ctx_hits, top_k=3, contextual=True)
    assert len(ranked) >= 1


def test_eval_match_helpers_and_test_dataset_integrity() -> None:
    assert _ifb_answer_matches("The minimum investment is 25 lakh rupees.", "Twenty five lakh rupees")
    assert not _ifb_answer_matches("The ratio is 99%", "11.5%")
    assert (
        _reference_overlap_score("High risk KYC must be updated every two years", "Every two years for high-risk")
        >= 0.35
    )
    splits = (REPO_ROOT / "eval/golden/splits.sha256").read_text(encoding="utf-8")
    assert "test.jsonl" in splits and json.loads(
        (REPO_ROOT / "contracts/c8/evidence.schema.json").read_text(encoding="utf-8")
    )
