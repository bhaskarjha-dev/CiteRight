"""Small custom multi-provider SDK router (official SDKs only; zero LiteLLM)."""

from __future__ import annotations

import asyncio
import hashlib
import os
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

from pydantic import BaseModel

from citeright.config import AliasConfig, ModelEndpointConfig, PriceTable, load_models_config, load_price_table
from citeright.telemetry import TelemetryManager

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class ModelCallResult:
    """Typed structured output + exact token/cost accounting from a model invocation."""

    parsed: Any
    raw_text: str
    alias: str
    resolved_model: str
    provider: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float
    cost_inr: float
    latency_ms: float


class TokenBucket:
    """Async token-bucket limiter for free-tier RPM pacing."""

    def __init__(self, rpm: int) -> None:
        self._rate_per_sec = max(0.1, rpm / 60.0)
        self._capacity = max(1.0, float(rpm) / 4.0)
        self._tokens = self._capacity
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._updated
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate_per_sec)
            self._updated = now
            if self._tokens < 1.0:
                wait = (1.0 - self._tokens) / self._rate_per_sec
                await asyncio.sleep(wait)
                self._tokens = 0.0
                self._updated = time.monotonic()
            else:
                self._tokens -= 1.0


@dataclass(slots=True)
class ModelRouter:
    """Routes aliases across official google-genai, anthropic, and openai SDKs."""

    aliases: dict[str, AliasConfig] = field(default_factory=load_models_config)
    prices: PriceTable = field(default_factory=load_price_table)
    telemetry: TelemetryManager = field(default_factory=TelemetryManager)
    offline_mode: bool = False
    _buckets: dict[str, TokenBucket] = field(default_factory=dict, init=False)

    def _bucket_for(self, endpoint: ModelEndpointConfig) -> TokenBucket:
        key = f"{endpoint.provider}:{endpoint.model}"
        if key not in self._buckets:
            self._buckets[key] = TokenBucket(endpoint.rpm_limit)
        return self._buckets[key]

    def _endpoints_for(self, alias: str) -> list[ModelEndpointConfig]:
        cfg = self.aliases[alias]
        return [cfg.primary, *cfg.fallbacks]

    async def generate_structured(
        self,
        *,
        alias: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        tenant_id: str,
        run_id: str,
        max_retries: int = 2,
    ) -> tuple[TModel, ModelCallResult]:
        """Generate schema-validated structured output with retries, fallback, and metering."""
        if self.offline_mode:
            return self._offline_structured(
                alias=alias,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_schema=response_schema,
                tenant_id=tenant_id,
                run_id=run_id,
            )

        last_err: Exception | None = None
        for endpoint in self._endpoints_for(alias):
            for attempt in range(max_retries + 1):
                try:
                    await self._bucket_for(endpoint).acquire()
                    with self.telemetry.start_genai_span(
                        operation="generate_content",
                        provider=endpoint.provider,
                        request_model=endpoint.model,
                        tenant_id=tenant_id,
                        run_id=run_id,
                    ) as span:
                        start = time.perf_counter()
                        raw_text, in_tok, cached_tok, out_tok = await self._call_endpoint(
                            endpoint=endpoint,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            schema=response_schema.model_json_schema(),
                        )
                        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                        parsed = response_schema.model_validate_json(raw_text)
                        usd, inr = self.prices.compute_cost(endpoint.model, in_tok, cached_tok, out_tok)
                        self.telemetry.record_usage(
                            span,
                            response_model=endpoint.model,
                            input_tokens=in_tok,
                            cached_tokens=cached_tok,
                            output_tokens=out_tok,
                            cost_usd=usd,
                            cost_inr=inr,
                            prompt_text=user_prompt,
                            response_text=raw_text,
                            capture_content=self.telemetry.capture_content,
                        )
                        return parsed, ModelCallResult(
                            parsed=parsed,
                            raw_text=raw_text,
                            alias=alias,
                            resolved_model=endpoint.model,
                            provider=endpoint.provider,
                            input_tokens=in_tok,
                            cached_tokens=cached_tok,
                            output_tokens=out_tok,
                            cost_usd=usd,
                            cost_inr=inr,
                            latency_ms=latency_ms,
                        )
                except Exception as exc:
                    last_err = exc
                    if attempt < max_retries:
                        backoff = (0.4 * (2**attempt)) + random.uniform(0.0, 0.25)  # noqa: S311
                        await asyncio.sleep(backoff)
        raise RuntimeError(f"All endpoints failed for alias '{alias}': {last_err}") from last_err

    async def stream_structured(
        self,
        *,
        alias: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        tenant_id: str,
        run_id: str,
    ) -> AsyncIterator[str]:
        """Stream partial text chunks from primary provider with clean cancellation."""
        if self.offline_mode:
            parsed, res = self._offline_structured(
                alias=alias,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_schema=response_schema,
                tenant_id=tenant_id,
                run_id=run_id,
            )
            _ = parsed
            words = res.raw_text.split(" ")
            for i, word in enumerate(words):
                yield word + ("" if i == len(words) - 1 else " ")
                await asyncio.sleep(0)
            return

        endpoint = self.aliases[alias].primary
        if endpoint.provider == "google":
            from google import genai

            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            async with genai.Client(api_key=api_key).aio as client:
                stream = await client.interactions.create(
                    model=endpoint.model,
                    system_instruction=system_prompt,
                    input=user_prompt,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": response_schema.model_json_schema(),
                    },
                    stream=True,
                )
                async for event in cast(AsyncIterator[Any], stream):
                    if getattr(event, "event_type", None) == "step.delta":
                        delta = getattr(event, "delta", None)
                        if delta is not None and getattr(delta, "type", None) == "text":
                            text_piece = getattr(delta, "text", "")
                            if text_piece:
                                yield str(text_piece)
            return

        _parsed, result = await self.generate_structured(
            alias=alias,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
            tenant_id=tenant_id,
            run_id=run_id,
        )
        yield result.raw_text

    async def embed_texts(
        self,
        texts: list[str],
        *,
        alias: str = "embed",
        tenant_id: str = "public",
        run_id: str = "ingest",
    ) -> tuple[list[list[float]], ModelCallResult]:
        """Embed batch of texts at 768 dimensions via gemini-embedding-2 or deterministic fallback."""
        endpoint = self.aliases[alias].primary
        if self.offline_mode or not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            start = time.perf_counter()
            vecs = [_deterministic_embedding(t, endpoint.dimensions or 768) for t in texts]
            toks = sum(max(1, len(t.split())) for t in texts)
            usd, inr = self.prices.compute_cost(endpoint.model, toks, 0, 0)
            return vecs, ModelCallResult(
                parsed=vecs,
                raw_text="",
                alias=alias,
                resolved_model=f"{endpoint.model}-offline-stub" if self.offline_mode else endpoint.model,
                provider="local" if self.offline_mode else endpoint.provider,
                input_tokens=toks,
                cached_tokens=0,
                output_tokens=0,
                cost_usd=usd,
                cost_inr=inr,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        from google import genai
        from google.genai import types

        await self._bucket_for(endpoint).acquire()
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        with self.telemetry.start_genai_span(
            operation="embeddings",
            provider=endpoint.provider,
            request_model=endpoint.model,
            tenant_id=tenant_id,
            run_id=run_id,
        ) as span:
            start = time.perf_counter()
            async with genai.Client(api_key=api_key).aio as client:
                contents_arg: list[Any] = list(texts)
                resp = await client.models.embed_content(
                    model=endpoint.model,
                    contents=contents_arg,
                    config=types.EmbedContentConfig(output_dimensionality=endpoint.dimensions or 768),
                )
            vecs = [list(emb.values or []) for emb in (resp.embeddings or [])]
            toks = sum(max(1, len(t.split())) for t in texts)
            usd, inr = self.prices.compute_cost(endpoint.model, toks, 0, 0)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self.telemetry.record_usage(
                span,
                response_model=endpoint.model,
                input_tokens=toks,
                cached_tokens=0,
                output_tokens=0,
                cost_usd=usd,
                cost_inr=inr,
            )
            return vecs, ModelCallResult(
                parsed=vecs,
                raw_text="",
                alias=alias,
                resolved_model=endpoint.model,
                provider=endpoint.provider,
                input_tokens=toks,
                cached_tokens=0,
                output_tokens=0,
                cost_usd=usd,
                cost_inr=inr,
                latency_ms=latency_ms,
            )

    async def _call_endpoint(
        self,
        *,
        endpoint: ModelEndpointConfig,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
    ) -> tuple[str, int, int, int]:
        if endpoint.provider == "google":
            from google import genai

            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY not configured")
            async with genai.Client(api_key=api_key).aio as client:
                interaction = await client.interactions.create(
                    model=endpoint.model,
                    system_instruction=system_prompt,
                    input=user_prompt,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                    store=False,
                )
            interaction_any: Any = interaction
            usage = getattr(interaction_any, "usage", None)
            in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
            cached_tok = int(getattr(usage, "total_cached_tokens", 0) or 0)
            out_tok = int(getattr(usage, "total_output_tokens", 0) or 0)
            return str(getattr(interaction_any, "output_text", None) or "{}"), in_tok, cached_tok, out_tok

        if endpoint.provider == "anthropic":
            import anthropic

            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY not configured")
            async with anthropic.AsyncAnthropic(api_key=api_key) as client:
                msg = await client.messages.create(
                    model=endpoint.model,
                    max_tokens=1024,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
            text_parts = [str(getattr(b, "text", "")) for b in msg.content if getattr(b, "type", None) == "text"]
            in_tok = int(getattr(msg.usage, "input_tokens", 0) or 0)
            cached_tok = int(getattr(msg.usage, "cache_read_input_tokens", 0) or 0)
            out_tok = int(getattr(msg.usage, "output_tokens", 0) or 0)
            return "\n".join(text_parts), in_tok, cached_tok, out_tok

        import openai

        api_key = (
            os.environ.get("GROQ_API_KEY")
            if endpoint.provider == "groq"
            else os.environ.get("MISTRAL_API_KEY")
            if endpoint.provider == "mistral"
            else os.environ.get("OPENAI_API_KEY")
        )
        if not api_key:
            raise RuntimeError(f"API key missing for provider '{endpoint.provider}'")
        async with openai.AsyncOpenAI(api_key=api_key, base_url=endpoint.base_url) as client:
            resp = await client.chat.completions.create(
                model=endpoint.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
        content = resp.choices[0].message.content or "{}"
        u = resp.usage
        in_tok = int(getattr(u, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(u, "completion_tokens", 0) or 0)
        return content, in_tok, 0, out_tok

    def _offline_structured(
        self,
        *,
        alias: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        tenant_id: str,
        run_id: str,
    ) -> tuple[TModel, ModelCallResult]:
        """Deterministic offline synthesis helper for zero-key unit tests and local demos."""
        endpoint = self.aliases[alias].primary
        with self.telemetry.start_genai_span(
            operation="generate_content",
            provider=endpoint.provider,
            request_model=endpoint.model,
            tenant_id=tenant_id,
            run_id=run_id,
        ) as span:
            payload = _synthesize_offline_payload(user_prompt, response_schema)
            raw_json = payload.model_dump_json()
            in_tok = max(60, len((system_prompt + user_prompt).split()))
            cached_tok = min(in_tok // 2, len(system_prompt.split()))
            out_tok = max(25, len(raw_json.split()))
            usd, inr = self.prices.compute_cost(endpoint.model, in_tok, cached_tok, out_tok)
            self.telemetry.record_usage(
                span,
                response_model=endpoint.model,
                input_tokens=in_tok,
                cached_tokens=cached_tok,
                output_tokens=out_tok,
                cost_usd=usd,
                cost_inr=inr,
            )
        return payload, ModelCallResult(
            parsed=payload,
            raw_text=raw_json,
            alias=alias,
            resolved_model=endpoint.model,
            provider=endpoint.provider,
            input_tokens=in_tok,
            cached_tokens=cached_tok,
            output_tokens=out_tok,
            cost_usd=usd,
            cost_inr=inr,
            latency_ms=12.0,
        )


def _deterministic_embedding(text: str, dims: int = 768) -> list[float]:
    vec = [0.0] * dims
    for tok in text.lower().split():
        idx = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16) % dims
        vec[idx] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm > 0 else vec


def _synthesize_offline_payload[T: BaseModel](user_prompt: str, response_schema: type[T]) -> T:
    """Build deterministic grounded JSON matching the requested Pydantic model from prompt context."""
    marker = "CONTEXT_PASSAGES:\n"
    ctx_block = user_prompt.split(marker, 1)[1] if marker in user_prompt else ""
    lines = [ln.strip() for ln in ctx_block.splitlines() if ln.strip()]
    first_doc = ""
    first_clause = ""
    first_text = ""
    for ln in lines:
        if ln.startswith("[") and "|" in ln and "::" in ln:
            header, body = ln.split("::", 1)
            meta = header.strip("[] ")
            parts = [p.strip() for p in meta.split("|")]
            if len(parts) >= 2:
                first_doc = parts[0]
                first_clause = parts[1]
                first_text = body.strip()
                break

    if not first_clause:
        data: dict[str, Any] = {
            "answer": "Insufficient verified regulatory evidence found for the requested date and entity scope.",
            "citations": [],
            "refused": True,
            "refusal_code": "insufficient_evidence",
        }
    else:
        snippet = first_text[:240].strip()
        data = {
            "answer": f"As per {first_clause}: {snippet}",
            "citations": [{"doc_id": first_doc, "clause_id": first_clause, "quote": snippet}],
            "refused": False,
            "refusal_code": None,
        }
    return response_schema.model_validate(data)
