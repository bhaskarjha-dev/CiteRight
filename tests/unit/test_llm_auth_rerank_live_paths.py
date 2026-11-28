"""Tests for live-mode ModelRouter SDK paths, OAuth 2.1 RS verifier modes, and ONNX reranker."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import jwt
import numpy as np
import pytest
import respx
from cryptography.hazmat.primitives.asymmetric import ec
from jwt.algorithms import ECAlgorithm
from pydantic import BaseModel

from citeright.api.app import create_app
from citeright.auth.oauth import AuthError, OAuth21Verifier, build_protected_resource_metadata
from citeright.config import Settings
from citeright.db.retrieval import ClauseCandidate
from citeright.ingest.tenants import FIRM_SPECS
from citeright.llm import ModelRouter
from citeright.rerank import OnnxCrossEncoderReranker, build_reranker
from citeright.telemetry import JsonListSpanExporter, TelemetryManager
from citeright.testing_oidc import EphemeralOIDCIssuer


class _MockAnswerSchema(BaseModel):
    answer: str


@pytest.mark.anyio
async def test_model_router_sdk_paths_streaming_and_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mistral-key")

    class _AsyncCtx:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        async def __aenter__(self) -> Any:
            return self._inner

        async def __aexit__(self, *_args: Any) -> None:
            return None

    class _FakeInteractions:
        async def create(self, **kwargs: Any) -> Any:
            if kwargs.get("stream"):

                async def _gen() -> Any:
                    yield SimpleNamespace(event_type="step.delta", delta=SimpleNamespace(type="text", text="Hel"))
                    yield SimpleNamespace(event_type="step.delta", delta=SimpleNamespace(type="text", text="lo"))

                return _gen()
            return SimpleNamespace(
                output_text='{"answer": "google ok"}',
                usage=SimpleNamespace(total_input_tokens=100, total_cached_tokens=40, total_output_tokens=20),
            )

    class _FakeModels:
        async def embed_content(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.25] * 768)])

    fake_genai_aio = SimpleNamespace(interactions=_FakeInteractions(), models=_FakeModels())
    fake_genai_mod = types.ModuleType("google.genai")
    fake_genai_mod.Client = lambda **_kw: SimpleNamespace(aio=_AsyncCtx(fake_genai_aio))  # type: ignore[attr-defined]
    fake_types_mod = types.ModuleType("google.genai.types")
    fake_types_mod.EmbedContentConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_google_pkg = types.ModuleType("google")
    fake_google_pkg.genai = fake_genai_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google_pkg)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types_mod)

    class _FakeAnthropicClient:
        def __init__(self, **_kw: Any) -> None:
            self.messages = SimpleNamespace(create=self._create)

        async def _create(self, **_kw: Any) -> Any:
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text='{"answer": "anthropic ok"}')],
                usage=SimpleNamespace(input_tokens=80, cache_read_input_tokens=20, output_tokens=15),
            )

        async def __aenter__(self) -> _FakeAnthropicClient:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

    fake_anthropic = types.ModuleType("anthropic")
    fake_anthropic.AsyncAnthropic = _FakeAnthropicClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic)

    class _FakeOpenAIClient:
        def __init__(self, **_kw: Any) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **_kw: Any) -> Any:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer": "openai ok"}'))],
                usage=SimpleNamespace(prompt_tokens=60, completion_tokens=10),
            )

        async def __aenter__(self) -> _FakeOpenAIClient:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

    fake_openai = types.ModuleType("openai")
    fake_openai.AsyncOpenAI = _FakeOpenAIClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    exporter = JsonListSpanExporter()
    telemetry = TelemetryManager(capture_content=True, json_exporter=exporter)
    router = ModelRouter(telemetry=telemetry, offline_mode=False)

    g_parsed, g_res = await router.generate_structured(
        alias="chat-default",
        system_prompt="sys",
        user_prompt="user",
        response_schema=_MockAnswerSchema,
        tenant_id="tenant_a",
        run_id="r1",
    )
    assert g_parsed.answer == "google ok" and g_res.cached_tokens == 40
    assert "gen_ai.input.messages" in exporter.spans[-1]["attributes"]

    stream_chunks = [
        c
        async for c in router.stream_structured(
            alias="chat-default",
            system_prompt="sys",
            user_prompt="user",
            response_schema=_MockAnswerSchema,
            tenant_id="tenant_a",
            run_id="r2",
        )
    ]
    assert "".join(stream_chunks) == "Hello"

    vecs, emb_res = await router.embed_texts(["RBI periodic KYC updation"], tenant_id="tenant_a", run_id="r3")
    assert len(vecs) == 1 and len(vecs[0]) == 768 and emb_res.provider == "google"

    # Direct provider calls for Anthropic & OpenAI aliases + offline stream check
    from citeright.config import ModelEndpointConfig

    a_out = await router._call_endpoint(
        endpoint=ModelEndpointConfig(provider="anthropic", model="claude-sonnet-4-5"),
        system_prompt="s",
        user_prompt="u",
        schema={},
    )
    assert "anthropic ok" in a_out[0]
    o_out = await router._call_endpoint(
        endpoint=ModelEndpointConfig(provider="openai", model="gpt-4.1-mini"),
        system_prompt="s",
        user_prompt="u",
        schema={},
    )
    assert "openai ok" in o_out[0]


@pytest.mark.anyio
async def test_oauth_modes_iap_alb_jwks_and_metadata(tmp_path: Path) -> None:
    issuer = EphemeralOIDCIssuer()
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps(issuer.jwks()), encoding="utf-8")

    # Local JSON file JWKS + error codes
    file_verifier = OAuth21Verifier(
        expected_issuer=issuer.issuer,
        expected_audience=issuer.audience,
        jwks_url=str(jwks_file),
    )
    valid_tok = issuer.issue_token(sub="u1", tenant_id="tenant_a", acl_groups=["tenant_a:compliance"])
    principal = file_verifier.verify_headers({"Authorization": f"Bearer {valid_tok}"})
    assert principal.tenant_id == "tenant_a"

    wrong_aud_tok = jwt.encode(
        {
            "sub": "u1",
            "iss": issuer.issuer,
            "aud": "https://wrong.aud",
            "tenant_id": "tenant_a",
            "acl_groups": ["tenant_a:compliance"],
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        issuer._private_key,
        algorithm="RS256",
        headers={"kid": issuer.kid},
    )
    with pytest.raises(AuthError) as exc_aud:
        file_verifier.verify_headers({"Authorization": f"Bearer {wrong_aud_tok}"})
    assert exc_aud.value.code == "invalid_audience"

    wrong_iss_tok = jwt.encode(
        {
            "sub": "u1",
            "iss": "https://wrong.issuer",
            "aud": issuer.audience,
            "tenant_id": "tenant_a",
            "acl_groups": ["tenant_a:compliance"],
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        issuer._private_key,
        algorithm="RS256",
        headers={"kid": issuer.kid},
    )
    with pytest.raises(AuthError) as exc_iss:
        file_verifier.verify_headers({"Authorization": f"Bearer {wrong_iss_tok}"})
    assert exc_iss.value.code == "invalid_issuer"

    no_tenant_tok = jwt.encode(
        {
            "sub": "u1",
            "iss": issuer.issuer,
            "aud": issuer.audience,
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        issuer._private_key,
        algorithm="RS256",
        headers={"kid": issuer.kid},
    )
    with pytest.raises(AuthError) as exc_claims:
        file_verifier.verify_headers({"Authorization": f"Bearer {no_tenant_tok}"})
    assert exc_claims.value.status_code == 403

    # Remote JWKS via respx + IAP mode + directory lookup
    remote_verifier = OAuth21Verifier(
        auth_mode="iap",
        expected_audience=issuer.audience,
        jwks_url="https://auth.example.test/jwks.json",
        principal_directory={("https://cloud.google.com/iap", "iap-user"): ("tenant_b", ("tenant_b:compliance",))},
    )
    iap_tok = jwt.encode(
        {
            "sub": "iap-user",
            "iss": "https://cloud.google.com/iap",
            "aud": issuer.audience,
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        issuer._private_key,
        algorithm="RS256",
        headers={"kid": issuer.kid},
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://auth.example.test/jwks.json").mock(return_value=httpx.Response(200, json=issuer.jwks()))
        iap_principal = remote_verifier.verify_headers({"X-Goog-IAP-JWT-Assertion": iap_tok})
    assert iap_principal.tenant_id == "tenant_b"

    # AWS ALB ES256 mode with signer check
    ec_priv = ec.generate_private_key(ec.SECP256R1())
    ec_jwk = json.loads(ECAlgorithm(ECAlgorithm.SHA256).to_jwk(ec_priv.public_key()))
    ec_jwk["kid"] = "alb-ec-1"
    alb_verifier = OAuth21Verifier(
        auth_mode="alb",
        expected_issuer=issuer.issuer,
        expected_audience=issuer.audience,
        jwks={"keys": [ec_jwk]},
        expected_alb_arn="arn:aws:elasticloadbalancing:ap-south-1:123:loadbalancer/app/citeright",
    )
    alb_tok = jwt.encode(
        {
            "sub": "alb-u",
            "iss": issuer.issuer,
            "aud": issuer.audience,
            "tenant_id": "tenant_a",
            "acl_groups": ["tenant_a:compliance"],
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        ec_priv,
        algorithm="ES256",
        headers={
            "kid": "alb-ec-1",
            "signer": "arn:aws:elasticloadbalancing:ap-south-1:123:loadbalancer/app/citeright",
        },
    )
    assert alb_verifier.verify_headers({"X-Amzn-Oidc-Data": alb_tok}).tenant_id == "tenant_a"

    meta = build_protected_resource_metadata(resource_url=issuer.audience, issuer_url=issuer.issuer)
    assert meta["authorization_servers"] == [issuer.issuer]

    app = create_app(
        settings=Settings(
            oauth_issuer=issuer.issuer,
            oauth_audience=issuer.audience,
            oauth_protected_resource_url=issuer.audience,
        ),
        verifier=file_verifier,
        offline_mode=True,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://citeright.test") as client,
    ):
        wk = await client.get("/.well-known/oauth-protected-resource")
        assert wk.status_code == 200
        assert wk.json()["resource"] == issuer.audience


@pytest.mark.anyio
async def test_onnx_reranker_fallback_and_mocked_session() -> None:
    cand_low = ClauseCandidate(
        clause_version_id="c1@2025",
        clause_id="doc#1",
        doc_id="doc",
        doc_title="Doc",
        issuer="RBI",
        official_ref="RBI/1",
        version=date(2025, 1, 1),
        effective_from=date(2025, 1, 1),
        superseded_on=None,
        applies_to=("bank",),
        heading_path=("S1",),
        page_start=1,
        page_end=1,
        char_start=0,
        char_end=20,
        text="unrelated note",
        text_sha256="a" * 64,
        link_only=False,
        source_url="https://rbi.org.in",
        tenant_id=FIRM_SPECS[0].tenant_id,
        classification="internal",
        rrf_score=0.01,
    )
    cand_high = replace(
        cand_low,
        clause_id="doc#2",
        text="high risk periodic KYC updation",
    )

    missing_onnx = build_reranker("onnx", model_path="/nonexistent/model/dir")
    assert await missing_onnx.rerank("q", []) == []
    fallback_res = await missing_onnx.rerank("periodic KYC", [cand_low, cand_high], top_k=2)
    assert fallback_res[0].clause_id == "doc#2"

    # Inject mocked ONNX session and tokenizer to verify logits -> sigmoid ordering.
    onnx_rr = OnnxCrossEncoderReranker("/mock")
    onnx_rr._tokenizer = SimpleNamespace(
        encode_batch=lambda pairs: [
            SimpleNamespace(ids=[1, 2], attention_mask=[1, 1], type_ids=[0, 0]) for _ in pairs
        ]
    )
    onnx_rr._session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input_ids"), SimpleNamespace(name="token_type_ids")],
        run=lambda _out, _inp: [np.array([-1.0, 2.5], dtype=float)],
    )
    scored = await onnx_rr.rerank("periodic KYC", [cand_low, cand_high], top_k=2)
    assert scored[0].clause_id == "doc#2"
    assert (scored[0].rerank_score or 0.0) > 0.9

    ctx_scored = await onnx_rr.rerank("periodic KYC", [cand_low, cand_high], top_k=2, contextual=True)
    assert ctx_scored[0].clause_id == "doc#2"


@pytest.mark.anyio
async def test_local_onnx_embedder_local_openai_contextual_and_rbi_html_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from citeright.config import ModelEndpointConfig
    from citeright.ingest.fixtures import load_inmemory_fixture_store
    from citeright.ingest.parser import extract_clean_rbi_html
    from citeright.llm import _LocalOnnxEmbedder

    # 1. Mocked _LocalOnnxEmbedder + ModelRouter(use_local_embed=True)
    fake_emb = _LocalOnnxEmbedder.__new__(_LocalOnnxEmbedder)
    fake_emb._pad_id = 1
    fake_emb._input_names = {"input_ids", "attention_mask"}
    fake_emb._tokenizer = SimpleNamespace(  # type: ignore[assignment]
        encode_batch=lambda items: [SimpleNamespace(ids=[1, 2, 3], attention_mask=[1, 1, 1]) for _ in items]
    )
    fake_emb._session = SimpleNamespace(  # type: ignore[assignment]
        get_inputs=lambda: [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")],
        run=lambda _out, inp: [np.ones((inp["input_ids"].shape[0], 3, 768), dtype=np.float32)],
    )
    monkeypatch.setattr("citeright.llm.get_local_onnx_embedder", lambda: fake_emb)
    router = ModelRouter(offline_mode=False, use_local_embed=True)
    vecs, emb_res = await router.embed_texts(["उच्च जोखिम केवाईसी"], tenant_id="tenant_a", run_id="r-local")
    assert emb_res.resolved_model == "multilingual-e5-base-onnx"
    assert len(vecs) == 1 and abs(sum(v * v for v in vecs[0]) - 1.0) < 1e-4

    # 2. local_openai _call_endpoint with json_schema & <think> stripping
    captured_rf: list[Any] = []

    class _FakeLocalOpenAI:
        def __init__(self, **_kw: Any) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kw: Any) -> Any:
            captured_rf.append(kw.get("response_format"))
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='<think>internal trace</think>{"answer": "local qwen ok"}')
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=90, completion_tokens=18),
            )

        async def __aenter__(self) -> _FakeLocalOpenAI:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

    fake_openai = types.ModuleType("openai")
    fake_openai.AsyncOpenAI = _FakeLocalOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    raw, in_t, _cached_t, out_t = await router._call_endpoint(
        endpoint=ModelEndpointConfig(
            provider="local_openai",
            model="Qwen3-4B-Q4_K_M",
            api_mode="openai_compat",
            base_url="http://127.0.0.1:8089/v1",
        ),
        system_prompt="sys",
        user_prompt="user",
        schema={"type": "object", "properties": {"answer": {"type": "string"}}},
    )
    assert raw == '{"answer": "local qwen ok"}'
    assert in_t == 90 and out_t == 18
    assert captured_rf[0]["type"] == "json_schema"

    # 3. InMemoryCorpusStore BM25 & contextual search
    store = load_inmemory_fixture_store("corpus-fixture-v2")
    bm25_hits = await store.search_hybrid(
        tenant_id="tenant_a",
        acl_groups=("tenant_a:compliance",),
        query_text="periodic KYC high risk two years",
        query_vector=None,
        as_of=date(2026, 6, 1),
        mode="lexical",
        lexical_scoring="bm25",
        contextual=True,
    )
    assert any(h.clause_id == "rbi-md-dor-kyc-2025-11-28#38.a.ii" for h in bm25_hits)

    # 4. extract_clean_rbi_html strips Hindi nav menu & unwraps outer layout tables while preserving leaf table
    if importlib.util.find_spec("bs4") is not None:
        noisy_html = (
            "<html><body><div class='menu'>अस्वीकरण और नेविगेशन</div>"
            "<div id='annual'><table class='tablebg'><tr><td>"
            "<p>RBI Master Direction body clause 1.</p>"
            "<table><tr><th>Risk</th><th>Years</th></tr><tr><td>High</td><td>2</td></tr></table>"
            "</td></tr></table></div></body></html>"
        )
        cleaned = extract_clean_rbi_html(noisy_html, title="RBI Clean Test")
        assert "नेविगेशन" not in cleaned
        assert "tablebg" not in cleaned
        assert "<th>Risk</th>" in cleaned
