"""Unit and property tests for doc_id generation, supersession intervals, and embedding cache."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from citeright.ingest.embedder import DiskEmbeddingCache, embed_clauses_with_cache
from citeright.ingest.parser import chunk_markdown_to_clauses, make_doc_id
from citeright.ingest.supersession import LineageEdge, build_clause_versions, extract_lineage_hints


@given(
    issuer=st.sampled_from(["RBI", "SEBI", "FCA"]),
    doc_type=st.sampled_from(["master_direction", "circular", "notice"]),
    ref=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/-.", min_size=4, max_size=24),
)
def test_doc_id_deterministic_and_url_independent(issuer: str, doc_type: str, ref: str) -> None:
    d1 = make_doc_id(issuer, doc_type, ref, date(2025, 11, 14))
    d2 = make_doc_id(issuer, doc_type, ref, date(2025, 11, 14))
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
async def test_disk_embedding_cache_skips_recompute(tmp_path: Path) -> None:
    class CountingEmbedder:
        model_name = "text-embedding-004"
        calls = 0

        async def embed_batch(self, texts: list[str]) -> list[list[float]]:
            self.calls += len(texts)
            return [[0.1] * 768 for _ in texts]

    cache = DiskEmbeddingCache(tmp_path / "emb.jsonl")
    backend = CountingEmbedder()
    clauses: list[dict[str, object]] = [{"text_sha256": "a" * 64, "text": "Clause alpha"}]
    assert await embed_clauses_with_cache(clauses, backend, cache) == 1
    assert await embed_clauses_with_cache(clauses, backend, cache) == 0
    assert backend.calls == 1


@pytest.mark.anyio
async def test_fetcher_skips_sebi_body_download(tmp_path: Path) -> None:
    from citeright.ingest.fetcher import PoliteFetcher

    fetcher = PoliteFetcher(tmp_path / "raw")
    sebi = await fetcher.fetch_bytes(
        "https://www.sebi.gov.in/legal/circulars/demo.pdf",
        skip_body_download=True,
    )
    assert sebi.from_cache is True
    assert not sebi.local_path.exists()
