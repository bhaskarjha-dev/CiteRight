"""Canonical Pydantic schemas defining the C3 HTTP/SSE and MCP API contract."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class PassageSpan(BaseModel):
    """Exact page and character span of a cited regulatory clause."""

    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)


class SearchRequest(BaseModel):
    """Request payload for POST /v1/search."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    as_of: date | None = None
    applies_to: str | None = None
    include_superseded: bool = False
    exclude_doc_ids: list[str] = Field(default_factory=list)
    exclude_clause_ids: list[str] = Field(default_factory=list)
    snapshot_tag: str | None = None


class SearchResultItem(BaseModel):
    """Single ranked regulatory clause returned by search."""

    doc_id: str
    clause_id: str
    version: date
    applies_to: list[str]
    span: PassageSpan
    score: float
    snippet: str
    link_url: str
    link_only: bool = False


class SearchResponse(BaseModel):
    """Response payload for POST /v1/search."""

    snapshot_tag: str
    trace_id: str
    results: list[SearchResultItem]


class ModelCallDetail(BaseModel):
    """Per-model-call accounting detail aligned with C3/C5."""

    operation: str
    alias: str
    resolved_model: str
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    latency_ms: float = 0.0


class UsageSummary(BaseModel):
    """Aggregated token, list-price cost, and latency metrics."""

    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    calls: list[ModelCallDetail] = Field(default_factory=list)


class AnswerCitation(BaseModel):
    """Verified inline citation attached to an answer."""

    doc_id: str
    clause_id: str
    span: PassageSpan
    quote: str
    link_url: str
    link_only: bool = False


class AnswerRequest(BaseModel):
    """Request payload for POST /v1/answer."""

    question: str = Field(..., min_length=1, max_length=2000)
    stream: bool = False
    as_of: date | None = None
    applies_to: str | None = None
    snapshot_tag: str | None = None


class AnswerResponse(BaseModel):
    """Response payload for POST /v1/answer."""

    answer: str
    citations: list[AnswerCitation]
    refused: bool
    refusal_code: str | None = None
    snapshot_tag: str
    as_of: date
    disclaimer: str = "not legal advice, verify at source"
    usage: UsageSummary
    trace_id: str


class ChangeRecord(BaseModel):
    """Document supersession, amendment, or repeal transition."""

    source_doc_id: str
    target_doc_id: str
    relation_type: Literal["amends", "supersedes", "repeals"]
    effective_from: date
    affected_clauses: list[str] = Field(default_factory=list)
    evidence_note: str = ""
    snapshot_tag: str


class ChangesResponse(BaseModel):
    """Response payload for GET /v1/changes."""

    since: str
    snapshot_tag: str
    changes: list[ChangeRecord]
    trace_id: str


class PassageResponse(BaseModel):
    """Canonical passage and lineage payload returned by MCP get_passage."""

    passage_id: str
    doc_id: str
    clause_id: str
    version: date
    effective_from: date
    superseded_on: date | None = None
    applies_to: list[str]
    span: PassageSpan
    text: str
    link_url: str
    link_only: bool = False
    lineage: list[ChangeRecord] = Field(default_factory=list)
    snapshot_tag: str


class StreamEventEnvelope(BaseModel):
    """Canonical SSE event schema aligned across C3 and C4."""

    seq: int
    timestamp: datetime
    trace_id: str
    type: Literal[
        "run.started",
        "text.delta",
        "citation",
        "usage",
        "error",
        "run.finished",
    ]
    payload: dict[str, Any]
