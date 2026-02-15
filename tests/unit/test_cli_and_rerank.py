"""Unit tests for cross-encoder reranker interface, CLI parser, and table audit rendering."""

from __future__ import annotations

from datetime import date

import pytest

from citeright.cli import build_parser
from citeright.db.retrieval import ClauseCandidate
from citeright.ingest.parser import ParsedTableAudit, render_table_audit_markdown
from citeright.rerank import OnnxCrossEncoderReranker, build_reranker


def _cand(clause_id: str, text: str, rrf: float = 0.02) -> ClauseCandidate:
    return ClauseCandidate(
        clause_version_id=f"{clause_id}@2026-01-01",
        clause_id=clause_id,
        doc_id="doc-1",
        doc_title="Doc 1",
        issuer="RBI",
        official_ref="RBI/2025-26/100",
        version=date(2026, 1, 1),
        effective_from=date(2026, 1, 1),
        superseded_on=None,
        applies_to=("commercial_bank",),
        heading_path=("Chapter 1",),
        page_start=1,
        page_end=1,
        char_start=0,
        char_end=len(text),
        text=text,
        text_sha256="a" * 64,
        link_only=False,
        source_url="https://www.rbi.org.in",
        tenant_id="public",
        classification="public",
        rrf_score=rrf,
    )


@pytest.mark.anyio
async def test_reranker_prioritizes_exact_query_match_and_onnx_falls_back_cleanly() -> None:
    c1 = _cand("doc-1#1", "General administrative notice on holidays.")
    c2 = _cand("doc-1#2", "High risk KYC periodic updation every two years under RBI/2025-26/100.")
    reranker = build_reranker("lexical")
    ranked = await reranker.rerank("high risk KYC two years", [c1, c2], top_k=2)
    assert ranked[0].clause_id == "doc-1#2"

    onnx_rr = OnnxCrossEncoderReranker("nonexistent-local-onnx-dir")
    ranked_fallback = await onnx_rr.rerank("high risk KYC two years", [c1, c2], top_k=1)
    assert ranked_fallback[0].clause_id == "doc-1#2"


def test_cli_parser_and_table_audit_markdown() -> None:
    parser = build_parser()
    args = parser.parse_args(["eval", "--suite", "probes", "--mode", "stub"])
    assert args.command == "eval"
    assert args.suite == "probes"

    md = render_table_audit_markdown(
        [
            ParsedTableAudit(
                doc_id="rbi-md-1",
                table_index=1,
                page_number=4,
                row_count=5,
                col_count=3,
                non_empty_cell_ratio=0.93,
                headers=("A", "B", "C"),
                verified=True,
                notes="Checked",
            )
        ]
    )
    assert "Total audited tables: **1**" in md
    assert "Verified passing structural checks: **1**" in md
