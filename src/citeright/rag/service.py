"""End-to-end CiteRight retrieval, exact-match RLS cache, generation, and citation verification."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from typing import Any

from pydantic import BaseModel, Field

from citeright.api.schemas import (
    AnswerCitation,
    AnswerRequest,
    AnswerResponse,
    ChangeRecord,
    ChangesResponse,
    ModelCallDetail,
    PassageResponse,
    PassageSpan,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    StreamEventEnvelope,
    UsageSummary,
)
from citeright.auth.oauth import Principal
from citeright.config import Settings
from citeright.db.retrieval import ClauseCandidate, CorpusStore, extract_regulatory_refs
from citeright.llm import ModelRouter
from citeright.rag.validator import DraftCitation, validate_answer_citations
from citeright.rerank import LexicalOverlapReranker, OnnxCrossEncoderReranker, Reranker, build_reranker

SYSTEM_PROMPT = (
    "You are CiteRight, a regulatory compliance assistant for Indian financial regulation. "
    "Answer concisely (1-3 sentences) strictly from the authorized CONTEXT_PASSAGES provided below for the requested as_of date. "
    "Cite 1-2 directly supporting passages with exact doc_id, full clause_id (doc_id#suffix as shown in the bracket header), "
    "and a short verbatim substring quote (under 220 characters) from CONTEXT_PASSAGES. "
    "If the passages do not support an answer, set refused=true with refusal_code='insufficient_evidence'."
)


class _DraftCitationModel(BaseModel):
    doc_id: str
    clause_id: str
    quote: str


class _ModelStructuredAnswer(BaseModel):
    answer: str
    citations: list[_DraftCitationModel] = Field(default_factory=list)
    refused: bool = False
    refusal_code: str | None = None


class CiteRightService:
    """Stateless RAG and temporal retrieval service backed by PG FORCE RLS or fixture store."""

    def __init__(
        self,
        *,
        store: CorpusStore,
        router: ModelRouter,
        reranker: Reranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.router = router
        self.settings = settings or Settings()
        self.reranker = reranker or build_reranker(self.settings.rerank_backend)

    async def search(
        self,
        principal: Principal,
        req: SearchRequest,
        *,
        mode: str = "hybrid",
        use_reranker: bool = True,
        lexical_scoring: str | None = None,
        contextual: bool = False,
    ) -> SearchResponse:
        """Execute permission-first hybrid RRF retrieval and optional reranking."""
        as_of = req.as_of or date.today()
        snap = req.snapshot_tag or self.settings.snapshot_tag
        trace_id = self.router.telemetry.current_trace_id()
        if trace_id == "0" * 32:
            trace_id = uuid.uuid4().hex

        q_vec: list[float] | None = None
        if mode in {"hybrid", "dense"}:
            vecs, _ = await self.router.embed_texts(
                [req.query],
                tenant_id=principal.tenant_id,
                run_id=trace_id,
            )
            q_vec = vecs[0] if vecs else None

        candidates = await self.store.search_hybrid(
            tenant_id=principal.tenant_id,
            acl_groups=principal.acl_groups,
            query_text=req.query,
            query_vector=q_vec,
            as_of=as_of,
            top_k=max(20, req.top_k * 4),
            applies_to=req.applies_to,
            include_superseded=req.include_superseded,
            exclude_doc_ids=tuple(req.exclude_doc_ids),
            exclude_clause_ids=tuple(req.exclude_clause_ids),
            snapshot_tag=snap,
            mode=mode,
            lexical_scoring=lexical_scoring,
            contextual=contextual,
        )

        if use_reranker and candidates:
            if contextual and isinstance(self.reranker, (LexicalOverlapReranker, OnnxCrossEncoderReranker)):
                ranked = await self.reranker.rerank(req.query, candidates, top_k=req.top_k, contextual=True)
            else:
                ranked = await self.reranker.rerank(req.query, candidates, top_k=req.top_k)
        else:
            ranked = candidates[: req.top_k]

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
                score=float(c.rerank_score if c.rerank_score is not None else c.rrf_score),
                snippet=(f"Citation-only link: {c.source_url}" if c.link_only else c.text[:400]),
                link_url=c.source_url,
                link_only=c.link_only,
            )
            for c in ranked
        ]
        return SearchResponse(snapshot_tag=snap, trace_id=trace_id, results=items)

    async def answer(
        self,
        principal: Principal,
        req: AnswerRequest,
        *,
        model_alias: str | None = None,
    ) -> AnswerResponse:
        """Return a cited asOf answer or enumerated refusal with exact-match RLS cache."""
        active_alias = model_alias or self.settings.default_model_alias
        start = time.perf_counter()
        as_of = req.as_of or date.today()
        snap = req.snapshot_tag or self.settings.snapshot_tag
        trace_id = uuid.uuid4().hex

        cached = await self.store.get_exact_cache(
            tenant_id=principal.tenant_id,
            acl_groups=principal.acl_groups,
            snapshot_tag=snap,
            as_of=as_of,
            prompt_version=self.settings.prompt_version,
            query_text=req.question,
            model_alias=active_alias,
        )
        if cached is not None:
            cached["trace_id"] = trace_id
            cached["usage"]["cache_hit"] = True
            cached["usage"]["latency_ms"] = round((time.perf_counter() - start) * 1000.0, 2)
            return AnswerResponse.model_validate(cached)

        vecs, embed_call = await self.router.embed_texts(
            [req.question],
            tenant_id=principal.tenant_id,
            run_id=trace_id,
        )
        q_vec = vecs[0] if vecs else None

        candidates = await self.store.search_hybrid(
            tenant_id=principal.tenant_id,
            acl_groups=principal.acl_groups,
            query_text=req.question,
            query_vector=q_vec,
            as_of=as_of,
            top_k=20,
            applies_to=req.applies_to,
            snapshot_tag=snap,
        )
        top_passages = await self.reranker.rerank(req.question, candidates, top_k=5)

        if not top_passages or _has_unmatched_explicit_identifier(req.question, top_passages):
            total_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return AnswerResponse(
                answer="No active authorized regulatory clauses matched the query for the requested date.",
                citations=[],
                refused=True,
                refusal_code="insufficient_evidence",
                snapshot_tag=snap,
                as_of=as_of,
                usage=UsageSummary(
                    input_tokens=embed_call.input_tokens,
                    cost_usd=embed_call.cost_usd,
                    cost_inr=embed_call.cost_inr,
                    latency_ms=total_ms,
                    cache_hit=False,
                    calls=[
                        ModelCallDetail(
                            operation="embed",
                            alias="embed",
                            resolved_model=embed_call.resolved_model,
                            input_tokens=embed_call.input_tokens,
                            cost_usd=embed_call.cost_usd,
                            cost_inr=embed_call.cost_inr,
                            latency_ms=embed_call.latency_ms,
                        )
                    ],
                ),
                trace_id=trace_id,
            )

        user_prompt = _format_rag_prompt(req.question, as_of, top_passages)
        draft, gen_call = await self.router.generate_structured(
            alias=active_alias,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=_ModelStructuredAnswer,
            tenant_id=principal.tenant_id,
            run_id=trace_id,
        )

        validated = validate_answer_citations(
            draft_answer=draft.answer,
            draft_citations=[
                DraftCitation(doc_id=c.doc_id, clause_id=c.clause_id, quote=c.quote) for c in draft.citations
            ],
            refused_by_model=draft.refused,
            model_refusal_code=draft.refusal_code,
            authorized_candidates=top_passages,
        )

        total_ms = round((time.perf_counter() - start) * 1000.0, 2)
        calls = [
            ModelCallDetail(
                operation="embed",
                alias="embed",
                resolved_model=embed_call.resolved_model,
                input_tokens=embed_call.input_tokens,
                cost_usd=embed_call.cost_usd,
                cost_inr=embed_call.cost_inr,
                latency_ms=embed_call.latency_ms,
            ),
            ModelCallDetail(
                operation="generate",
                alias=gen_call.alias,
                resolved_model=gen_call.resolved_model,
                input_tokens=gen_call.input_tokens,
                cached_tokens=gen_call.cached_tokens,
                output_tokens=gen_call.output_tokens,
                cost_usd=gen_call.cost_usd,
                cost_inr=gen_call.cost_inr,
                latency_ms=gen_call.latency_ms,
            ),
        ]
        usage = UsageSummary(
            input_tokens=embed_call.input_tokens + gen_call.input_tokens,
            cached_tokens=gen_call.cached_tokens,
            output_tokens=gen_call.output_tokens,
            cost_usd=round(embed_call.cost_usd + gen_call.cost_usd, 8),
            cost_inr=round(embed_call.cost_inr + gen_call.cost_inr, 6),
            latency_ms=total_ms,
            cache_hit=False,
            calls=calls,
        )

        response = AnswerResponse(
            answer=validated.answer,
            citations=[
                AnswerCitation(
                    doc_id=c.doc_id,
                    clause_id=c.clause_id,
                    span=PassageSpan(
                        page_start=c.page_start,
                        page_end=c.page_end,
                        char_start=c.char_start,
                        char_end=c.char_end,
                    ),
                    quote=c.quote,
                    link_url=c.link_url,
                    link_only=c.link_only,
                )
                for c in validated.citations
            ],
            refused=validated.refused,
            refusal_code=validated.refusal_code.value if validated.refusal_code else None,
            snapshot_tag=snap,
            as_of=as_of,
            disclaimer=validated.disclaimer,
            usage=usage,
            trace_id=trace_id,
        )
        await self.store.put_exact_cache(
            tenant_id=principal.tenant_id,
            acl_groups=principal.acl_groups,
            snapshot_tag=snap,
            as_of=as_of,
            prompt_version=self.settings.prompt_version,
            query_text=req.question,
            model_alias=active_alias,
            response_json=response.model_dump(mode="json"),
        )
        return response

    async def stream_answer_events(
        self,
        principal: Principal,
        req: AnswerRequest,
        *,
        is_disconnected: Any = None,
    ) -> AsyncIterator[StreamEventEnvelope]:
        """Yield canonical C3/C4 SSE envelopes and stop downstream generation on disconnect."""
        trace_id = uuid.uuid4().hex
        seq = 1

        def make_event(event_type: Any, payload: dict[str, Any]) -> StreamEventEnvelope:
            nonlocal seq
            env = StreamEventEnvelope(
                seq=seq,
                timestamp=datetime.now(UTC),
                trace_id=trace_id,
                type=event_type,
                payload=payload,
            )
            seq += 1
            return env

        yield make_event(
            "run.started",
            {"tenant_id": principal.tenant_id, "as_of": (req.as_of or date.today()).isoformat()},
        )

        if is_disconnected is not None and await is_disconnected():
            return

        ans = await self.answer(principal, req)
        for idx in range(0, len(ans.answer), 48):
            if is_disconnected is not None and await is_disconnected():
                return
            yield make_event("text.delta", {"delta": ans.answer[idx : idx + 48]})

        for cit in ans.citations:
            yield make_event("citation", cit.model_dump(mode="json"))

        yield make_event("usage", ans.usage.model_dump(mode="json"))
        yield make_event(
            "run.finished",
            {
                "refused": ans.refused,
                "refusal_code": ans.refusal_code,
                "disclaimer": ans.disclaimer,
                "snapshot_tag": ans.snapshot_tag,
            },
        )

    async def get_passage(
        self,
        principal: Principal,
        passage_id: str,
        *,
        as_of: date | None = None,
        snapshot_tag: str | None = None,
    ) -> PassageResponse | None:
        """Retrieve a single authorized passage + lineage; returns None on missing or unauthorized."""
        eff_date = as_of or date.today()
        cand, lineage = await self.store.get_passage(
            tenant_id=principal.tenant_id,
            acl_groups=principal.acl_groups,
            passage_id=passage_id,
            as_of=eff_date,
            snapshot_tag=snapshot_tag,
        )
        if cand is None:
            return None
        safe_text = (
            f"Citation-only metadata record. Verify full circular text at {cand.source_url}."
            if cand.link_only
            else cand.text
        )
        return PassageResponse(
            passage_id=cand.clause_id,
            doc_id=cand.doc_id,
            clause_id=cand.clause_id,
            version=cand.version,
            effective_from=cand.effective_from,
            superseded_on=cand.superseded_on,
            applies_to=list(cand.applies_to),
            span=PassageSpan(
                page_start=cand.page_start,
                page_end=cand.page_end,
                char_start=cand.char_start,
                char_end=cand.char_end,
            ),
            text=safe_text,
            link_url=cand.source_url,
            link_only=cand.link_only,
            lineage=[
                ChangeRecord(
                    source_doc_id=ch.source_doc_id,
                    target_doc_id=ch.target_doc_id,
                    relation_type=ch.relation_type,  # type: ignore[arg-type]
                    effective_from=ch.effective_from,
                    affected_clauses=list(ch.affected_clauses),
                    evidence_note=ch.evidence_note,
                    snapshot_tag=ch.snapshot_tag,
                )
                for ch in lineage
            ],
            snapshot_tag=cand.snapshot_tag,
        )

    async def list_changes(
        self,
        principal: Principal,
        since: str,
    ) -> ChangesResponse:
        """Return supersession, amendment, and repeal diffs visible to caller since date/tag."""
        since_date = _parse_since_date(since)
        rows = await self.store.list_changes(
            tenant_id=principal.tenant_id,
            acl_groups=principal.acl_groups,
            since_date=since_date,
        )
        return ChangesResponse(
            since=since,
            snapshot_tag=self.settings.snapshot_tag,
            changes=[
                ChangeRecord(
                    source_doc_id=r.source_doc_id,
                    target_doc_id=r.target_doc_id,
                    relation_type=r.relation_type,  # type: ignore[arg-type]
                    effective_from=r.effective_from,
                    affected_clauses=list(r.affected_clauses),
                    evidence_note=r.evidence_note,
                    snapshot_tag=r.snapshot_tag,
                )
                for r in rows
            ],
            trace_id=uuid.uuid4().hex,
        )


def _has_unmatched_explicit_identifier(question: str, passages: list[ClauseCandidate]) -> bool:
    """Refuse when an explicit circular ID or canary token in the question is absent from retrieved rows."""
    refs = extract_regulatory_refs(question)
    if not refs:
        return False
    corpus_hay = " ".join(f"{p.doc_id} {p.clause_id} {p.official_ref} {p.text}" for p in passages).lower()
    return any(ref.lower() not in corpus_hay for ref in refs)


def _parse_since_date(since: str) -> date:
    clean = since.strip()
    if clean.startswith("corpus-") and len(clean) >= 17 and clean[7:17].count("-") == 2:
        try:
            return date.fromisoformat(clean[7:17])
        except ValueError:
            pass
    try:
        return date.fromisoformat(clean)
    except ValueError:
        return date(2020, 1, 1)


def _format_rag_prompt(question: str, as_of: date, passages: list[ClauseCandidate]) -> str:
    ctx_lines: list[str] = []
    for p in passages:
        flat_text = p.text.replace("\n", " ")
        max_chars = 620 if any("\u0900" <= ch <= "\u097f" for ch in flat_text) else 1100
        body = f"SEBI LINK-ONLY METADATA ({p.source_url}): {p.doc_title}" if p.link_only else flat_text[:max_chars]
        ctx_lines.append(f"[{p.doc_id} | {p.clause_id} | effective {p.effective_from}] :: {body}")
    return f"AS_OF_DATE: {as_of.isoformat()}\nQUESTION: {question}\n\nCONTEXT_PASSAGES:\n" + "\n".join(ctx_lines)
