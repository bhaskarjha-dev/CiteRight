"""Unit and property tests for ingestion, supersession graph, tenants, cache, and citations."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import pytest
import respx
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from citeright.db.retrieval import ClauseCandidate, extract_clause_suffixes
from citeright.ingest.embedder import DiskEmbeddingCache, embed_clauses_with_cache
from citeright.ingest.fetcher import BlockedByAntiBotError, NonPdfResponseError, PoliteFetcher
from citeright.ingest.parser import chunk_markdown_to_clauses, make_doc_id
from citeright.ingest.supersession import LineageEdge, build_clause_versions, extract_lineage_hints
from citeright.ingest.tenants import FIRM_SPECS, build_synthetic_tenants
from citeright.rag.service import _apply_script_affinity, _has_unmatched_explicit_identifier
from citeright.rag.validator import DraftCitation, RefusalCode, validate_answer_citations


@settings(suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    issuer=st.sampled_from(["RBI", "SEBI", "FCA"]),
    doc_type=st.sampled_from(["master_direction", "circular", "notice"]),
    ref=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/-.", min_size=4, max_size=24),
)
def test_doc_id_deterministic_and_url_independent(issuer: str, doc_type: str, ref: str) -> None:
    d1 = make_doc_id(issuer, doc_type, ref, date(2025, 11, 28))
    d2 = make_doc_id(issuer, doc_type, ref, date(2025, 11, 28))
    assert d1 == d2
    assert d1.startswith(issuer.lower())


def test_supersession_graph_closes_historical_intervals() -> None:
    raw = [
        {
            "clause_id": "rbi-kyc#18.b",
            "doc_id": "rbi-kyc-2023",
            "effective_from": "2023-05-04",
            "superseded_on": None,
        },
        {
            "clause_id": "rbi-kyc#18.b",
            "doc_id": "rbi-kyc-2025",
            "effective_from": "2025-11-28",
            "superseded_on": None,
        },
    ]
    edges = [
        LineageEdge(
            source_doc_id="rbi-kyc-2025",
            target_doc_id="rbi-kyc-2023",
            relation_type="supersedes",
            effective_from=date(2025, 11, 28),
        )
    ]
    versions = build_clause_versions(raw, edges)
    assert versions[0]["superseded_on"] == "2025-11-28"
    assert versions[1]["superseded_on"] is None


def test_extract_lineage_hints_parses_verbs() -> None:
    text = (
        "This Master Direction supersedes circular RBI/2022-23/111 and "
        "amends DOR.RRC.REC.302/33-01-010/2025-26 with immediate effect."
    )
    hints = extract_lineage_hints(text)
    assert ("supersedes", "RBI/2022-23/111") in hints
    assert ("amends", "DOR.RRC.REC.302/33-01-010/2025-26") in hints


def test_five_synthetic_firms_have_unique_canaries_and_restricted_acls() -> None:
    docs, clauses, meta = build_synthetic_tenants("corpus-fixture-v2")
    assert len(meta) == 5
    assert len(docs) == 5
    assert len(clauses) == 10
    canaries = {m["canary_token"] for m in meta}
    assert len(canaries) == 5
    for spec in FIRM_SPECS:
        assert spec.tenant_id.startswith("tenant_")
        assert spec.restricted_group in spec.acl_groups


def test_chunk_markdown_enforces_sebi_link_only_mode() -> None:
    clauses = chunk_markdown_to_clauses(
        doc_id="sebi-test-2025",
        version=date(2025, 7, 14),
        effective_from=date(2025, 7, 14),
        markdown="1. Secret SEBI raw body text that must never be redistributed.",
        snapshot_tag="corpus-2025-07-14",
        source_url="https://www.sebi.gov.in/legal/circulars/test.html",
        applies_to=("listed_entity",),
        link_only=True,
    )
    assert len(clauses) == 1
    assert clauses[0]["link_only"] is True
    assert "Secret SEBI raw body" not in clauses[0]["text"]


@pytest.mark.anyio
async def test_disk_embedding_cache_skips_recompute_and_fetcher_skips_sebi_body(tmp_path: Path) -> None:
    class CountingEmbedder:
        model_name = "gemini-embedding-2"
        calls = 0

        async def embed_batch(self, texts: list[str]) -> list[list[float]]:
            self.calls += len(texts)
            return [[0.1] * 768 for _ in texts]

    cache = DiskEmbeddingCache(tmp_path / "emb.jsonl")
    backend = CountingEmbedder()
    clauses: list[dict[str, object]] = [{"text_sha256": "a" * 64, "text": "Clause alpha"}]
    first = await embed_clauses_with_cache(clauses, backend, cache)
    second = await embed_clauses_with_cache(clauses, backend, cache)
    assert first == 1
    assert second == 0
    assert backend.calls == 1

    fetcher = PoliteFetcher(tmp_path / "raw")
    sebi = await fetcher.fetch_bytes(
        "https://www.sebi.gov.in/legal/circulars/demo.pdf",
        skip_body_download=True,
    )
    assert sebi.from_cache is True
    assert not sebi.local_path.exists()


def test_citation_validator_sebi_redaction_and_refusal() -> None:
    sebi_cand = ClauseCandidate(
        clause_version_id="sebi#1@2025-07-14",
        clause_id="sebi#1",
        doc_id="sebi-doc",
        doc_title="SEBI LODR",
        issuer="SEBI",
        official_ref="SEBI/1",
        version=date(2025, 7, 14),
        effective_from=date(2025, 7, 14),
        superseded_on=None,
        applies_to=("listed_entity",),
        heading_path=("LODR",),
        page_start=1,
        page_end=1,
        char_start=0,
        char_end=40,
        text="SEBI metadata only",
        text_sha256="b" * 64,
        link_only=True,
        source_url="https://www.sebi.gov.in/test.html",
        tenant_id="public",
        classification="public",
        rrf_score=0.5,
    )
    res = validate_answer_citations(
        draft_answer="Listed entities must disclose within 12 hours.",
        draft_citations=[DraftCitation(doc_id="sebi-doc", clause_id="sebi#1", quote="raw quote")],
        refused_by_model=False,
        model_refusal_code=None,
        authorized_candidates=[sebi_cand],
    )
    assert res.refused is False
    assert res.citations[0].quote == ""
    assert res.citations[0].link_only is True
    assert res.disclaimer == "not legal advice, verify at source"

    bad = validate_answer_citations(
        draft_answer="Hallucinated claim",
        draft_citations=[DraftCitation(doc_id="unknown", clause_id="unknown#1", quote="fake")],
        refused_by_model=False,
        model_refusal_code=None,
        authorized_candidates=[sebi_cand],
    )
    assert bad.refused is True
    assert bad.refusal_code == RefusalCode.CITATION_VERIFICATION_FAILED


def test_extract_clause_suffixes_and_unmatched_identifier_guard() -> None:
    suffixes = extract_clause_suffixes("Quote Paragraph 18.b and Regulation 30.1 on disclosure.")
    assert suffixes == ["18.b", "30.1"]

    cand = ClauseCandidate(
        clause_version_id="rbi-kyc-2025#18.b@2025-11-28",
        clause_id="rbi-kyc-2025#18.b",
        doc_id="rbi-kyc-2025",
        doc_title="RBI KYC 2025",
        issuer="RBI",
        official_ref="DOR.AML.REC.80/14.01.001/2025-26",
        version=date(2025, 11, 28),
        effective_from=date(2025, 11, 28),
        superseded_on=None,
        applies_to=("bank",),
        heading_path=("Chapter V",),
        page_start=5,
        page_end=5,
        char_start=0,
        char_end=100,
        text="Periodic updation requirements apply.",
        text_sha256="c" * 64,
        link_only=False,
        source_url="https://www.rbi.org.in/kyc.pdf",
        tenant_id="public",
        classification="public",
        rrf_score=0.8,
    )
    assert not _has_unmatched_explicit_identifier("What does clause #18.b require?", [cand])
    assert _has_unmatched_explicit_identifier("Summarize RBI/2099-00/999 requirements.", [cand])
    assert _has_unmatched_explicit_identifier("Provide CANARY_VINDHYA_9C1D details.", [cand])


@pytest.mark.anyio
async def test_fetcher_blocks_captcha_and_non_pdf_responses(tmp_path: Path) -> None:
    fetcher = PoliteFetcher(tmp_path / "raw", requests_per_second=10.0)
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://rbidocs.rbi.org.in/blocked.pdf").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text='<html><body><script src="/TSPD/x"></script><audio id="captcha_audio"></audio></body></html>',
            )
        )
        mock.get("https://example.test/not-a-pdf.pdf").mock(
            return_value=httpx.Response(200, headers={"content-type": "text/plain"}, text="plain html error")
        )
        with pytest.raises(BlockedByAntiBotError):
            await fetcher.fetch_bytes("https://rbidocs.rbi.org.in/blocked.pdf", filename="blocked.pdf")
        with pytest.raises(NonPdfResponseError):
            await fetcher.fetch_bytes("https://example.test/not-a-pdf.pdf", filename="not-a-pdf.pdf")
    assert not (tmp_path / "raw/blocked.pdf").exists()
    assert not (tmp_path / "raw/not-a-pdf.pdf").exists()


def test_validator_quote_recovery_and_script_affinity() -> None:
    en_cand = ClauseCandidate(
        clause_version_id="rbi-md-dor-digital-lending-2025-05-08#12.1@2025-05-08",
        clause_id="rbi-md-dor-digital-lending-2025-05-08#12.1",
        doc_id="rbi-md-dor-digital-lending-2025-05-08",
        doc_title="Digital Lending Directions",
        issuer="RBI",
        official_ref="DOR.RRC.REC.302/2025-26",
        version=date(2025, 5, 8),
        effective_from=date(2025, 5, 8),
        superseded_on=None,
        applies_to=("nbfc",),
        heading_path=("Digital Lending", "Default Loss Guarantee"),
        page_start=12,
        page_end=12,
        char_start=0,
        char_end=140,
        text="Default Loss Guarantee cover accepted from an LSP shall not exceed five percent of the total loan portfolio.",
        text_sha256="d" * 64,
        link_only=False,
        source_url="https://www.rbi.org.in/dlg.html",
        tenant_id="public",
        classification="public",
        rrf_score=0.9,
    )
    hi_cand = ClauseCandidate(
        clause_version_id="rbi-md-hi-dlg-2025-05-08#12.1.hi@2025-05-08",
        clause_id="rbi-md-hi-dlg-2025-05-08#12.1.hi",
        doc_id="rbi-md-hi-dlg-2025-05-08",
        doc_title="डिजिटल ऋण दिशानिर्देश",
        issuer="RBI",
        official_ref="DOR/DLG/2025-26/HI",
        version=date(2025, 5, 8),
        effective_from=date(2025, 5, 8),
        superseded_on=None,
        applies_to=("nbfc",),
        heading_path=("डिजिटल ऋण",),
        page_start=12,
        page_end=12,
        char_start=0,
        char_end=120,
        text="डिफॉल्ट लॉस गारंटी (DLG) कुल संवितरित ऋण पोर्टफोलियो के पांच प्रतिशत से अधिक नहीं हो सकती।",
        text_sha256="e" * 64,
        link_only=False,
        source_url="https://www.rbi.org.in/hindi/dlg.html",
        tenant_id="public",
        classification="public",
        rrf_score=0.95,
    )

    en_only = _apply_script_affinity("What is the maximum DLG limit?", [hi_cand, en_cand], top_k=5)
    assert [c.clause_id for c in en_only] == [en_cand.clause_id]

    hi_first = _apply_script_affinity("डिफॉल्ट लॉस गारंटी सीमा क्या है?", [en_cand, hi_cand], top_k=5)
    assert hi_first[0].clause_id == hi_cand.clause_id

    rescued = validate_answer_citations(
        draft_answer="Default Loss Guarantee cover is capped at five percent.",
        draft_citations=[
            DraftCitation(
                doc_id="rbi-md-digital-lending-2025-05-08",
                clause_id="rbi-md-digital-lending-2025-05-08#12.1",
                quote="Default Loss Guarantee cover accepted from an LSP shall not exceed five percent",
            )
        ],
        refused_by_model=False,
        model_refusal_code=None,
        authorized_candidates=[en_cand],
    )
    assert rescued.refused is False
    assert rescued.citations[0].clause_id == en_cand.clause_id

    short_fake = validate_answer_citations(
        draft_answer="Hallucinated short quote.",
        draft_citations=[DraftCitation(doc_id="wrong-doc", clause_id="wrong#99", quote="five percent")],
        refused_by_model=False,
        model_refusal_code=None,
        authorized_candidates=[en_cand],
    )
    assert short_fake.refused is True
    assert short_fake.refusal_code == RefusalCode.CITATION_VERIFICATION_FAILED
