"""Tests for real Docling PDF table extraction, SHA-256 cache idempotence, and CAPTCHA halt."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import httpx
import pytest
import respx

from citeright.config import REPO_ROOT
from citeright.ingest.parser import (
    ParsedDocumentResult,
    ParsedTableAudit,
    chunk_markdown_to_clauses,
    parse_pdf_with_docling,
    render_table_audit_markdown,
)
from citeright.ingest.pipeline import run_ingestion_sync, run_live_portal_discovery


def _build_minimal_pdf_bytes() -> bytes:
    """Create a valid single-page born-digital PDF with vector table lines."""
    lines = [
        "BT /F1 11 Tf 50 750 Td (1. RBI Master Direction KYC Annexure Table) Tj ET",
        "BT /F1 10 Tf 50 720 Td (Category) Tj 240 720 Td (Years) Tj 420 720 Td (Ref) Tj ET",
        "BT /F1 10 Tf 50 700 Td (High_Risk) Tj 240 700 Td (2) Tj 420 700 Td (RBI_100) Tj ET",
        "BT /F1 10 Tf 50 680 Td (Low_Risk) Tj 240 680 Td (10) Tj 420 680 Td (RBI_100) Tj ET",
        "50 735 m 520 735 l 50 715 m 520 715 l 50 695 m 520 695 l 50 675 m 520 675 l "
        "50 735 m 50 675 l 230 735 m 230 675 l 410 735 m 410 675 l 520 735 m 520 675 l S",
    ]
    stream = "\n".join(lines).encode("latin1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin1") + stream + b"\nendstream endobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin1"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin1"))
    pdf.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin1"))
    return bytes(pdf)


def test_docling_parses_pdf_and_renders_audit_markdown(tmp_path: Path) -> None:
    md = render_table_audit_markdown(
        [
            ParsedTableAudit(
                doc_id="rbi-sample-2026",
                table_index=1,
                page_number=1,
                row_count=3,
                col_count=3,
                non_empty_cell_ratio=1.0,
                headers=("Category", "Years", "Ref"),
                verified=True,
                notes="Verified check",
            )
        ]
    )
    assert "Total audited tables:" in md
    assert "| PASS |" in md

    pytest.importorskip("docling")
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(_build_minimal_pdf_bytes())
    parsed = parse_pdf_with_docling(
        pdf_path,
        doc_id="rbi-sample-2026",
        version=date(2026, 1, 1),
        effective_from=date(2026, 1, 1),
        snapshot_tag="corpus-2026-01-01",
        source_url="https://www.rbi.org.in/sample.pdf",
        applies_to=("commercial_bank",),
    )
    assert parsed.doc_id == "rbi-sample-2026"
    assert len(parsed.clauses) >= 1
    assert len(parsed.tables) >= 1


@pytest.mark.anyio
async def test_pipeline_sha256_cache_idempotence_and_captcha_halt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sources_path = REPO_ROOT / "configs/sources.yaml"
    pdf_bytes = _build_minimal_pdf_bytes()
    raw_dir = tmp_path / "raw"

    if importlib.util.find_spec("docling") is None:

        def _fake_parse(
            _pdf_path: Path,
            *,
            doc_id: str,
            version: date,
            effective_from: date,
            snapshot_tag: str,
            source_url: str,
            applies_to: tuple[str, ...],
            link_only: bool = False,
        ) -> ParsedDocumentResult:
            clauses = chunk_markdown_to_clauses(
                doc_id=doc_id,
                version=version,
                effective_from=effective_from,
                markdown="1. RBI Master Direction KYC Clause 18.b periodic review table.",
                snapshot_tag=snapshot_tag,
                source_url=source_url,
                applies_to=applies_to,
                link_only=link_only,
            )
            return ParsedDocumentResult(doc_id=doc_id, clauses=clauses, tables=[], extracted_refs=())

        monkeypatch.setattr("citeright.ingest.pipeline.parse_pdf_with_docling", _fake_parse)

    index_html = (
        '<a href="https://rbidocs.rbi.org.in/rdocs/notification/PDFs/SAMPLE1.PDF">Master Direction KYC</a>'
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx").mock(
            return_value=httpx.Response(200, headers={"content-type": "text/html"}, text=index_html)
        )
        mock.get("https://rbidocs.rbi.org.in/rdocs/notification/PDFs/SAMPLE1.PDF").mock(
            return_value=httpx.Response(200, headers={"content-type": "application/pdf"}, content=pdf_bytes)
        )
        docs1, clauses1, _edges1, _aud1, fresh1, blocked1 = await run_live_portal_discovery(
            sources_path,
            raw_dir=raw_dir,
            snapshot_tag="corpus-test-1",
            min_rbi_docs=1,
            target_min_tables=0,
        )
    assert len(docs1) == 1
    assert len(clauses1) >= 1
    assert fresh1 == 1
    assert blocked1 == []

    # Second run sees raw PDF + parsed SHA-256 cache -> 0 fresh parses and 0 HTTP calls.
    docs2, _clauses2, _edges2, _aud2, fresh2, blocked2 = await run_live_portal_discovery(
        sources_path,
        raw_dir=raw_dir,
        snapshot_tag="corpus-test-1",
        min_rbi_docs=1,
        target_min_tables=0,
    )
    assert len(docs2) == 1
    assert fresh2 == 0
    assert blocked2 == []

    # Blocked CAPTCHA test stops on first blocked PDF without fetching second PDF link.
    gated_dir = tmp_path / "gated"
    index_two = (
        '<a href="https://rbidocs.rbi.org.in/one.pdf">Doc 1</a>'
        '<a href="https://rbidocs.rbi.org.in/two.pdf">Doc 2</a>'
    )
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx").mock(
            return_value=httpx.Response(200, headers={"content-type": "text/html"}, text=index_two)
        )
        mock.get("https://rbidocs.rbi.org.in/one.pdf").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text='<html><body><audio id="captcha_audio"></audio></body></html>',
            )
        )
        docs3, _cl3, _ed3, _au3, fresh3, blocked3 = await run_live_portal_discovery(
            sources_path,
            raw_dir=gated_dir,
            snapshot_tag="corpus-gated",
            min_rbi_docs=2,
            target_min_tables=0,
        )
    assert docs3 == []
    assert fresh3 == 0
    assert len(blocked3) == 1


def test_run_ingestion_sync_offline_and_blocked_exit_codes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert run_ingestion_sync(offline_fixtures=True) == 0

    fake_root = tmp_path / "repo"
    (fake_root / "docs").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("citeright.ingest.pipeline.REPO_ROOT", fake_root)

    async def fake_blocked(
        *_a: object, **_kw: object
    ) -> tuple[list[dict[str, object]], list[dict[str, object]], list[object], list[object], int, list[str]]:
        return ([], [], [], [], 0, ["Target host 'rbidocs.rbi.org.in' gated behind captcha_audio"])

    monkeypatch.setattr("citeright.ingest.pipeline.run_live_portal_discovery", fake_blocked)
    monkeypatch.setattr("citeright.ingest.pipeline.write_c1_fixtures", lambda: None)
    assert run_ingestion_sync(snapshot_tag="corpus-blocked-test") == 2
    audit_text = (fake_root / "docs/table-audit.md").read_text(encoding="utf-8")
    assert "Total audited tables: **0**" in audit_text
    assert "captcha_audio" in audit_text
