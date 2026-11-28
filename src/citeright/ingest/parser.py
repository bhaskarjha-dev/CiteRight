"""Docling PDF parser and annexure table structural verification."""

from __future__ import annotations

import hashlib
import importlib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

_CLAUSE_NUM_RE = re.compile(
    r"^\s*(?:Section\s+|Para(?:graph)?\s+)?(\d+(?:\.\d+|[a-z]|\([a-z0-9]+\))*)[.):\s]+(.+)$"
)
_REF_TOKEN_RE = re.compile(r"(?:RBI/\d{4}-\d{2}/\d+|DOR\.[A-Z0-9./-]+/\d{4}-\d{2}|SEBI/[A-Z0-9/\-_]+)")


@dataclass(frozen=True, slots=True)
class ParsedTableAudit:
    """Structural verification record for one extracted PDF annexure table."""

    doc_id: str
    table_index: int
    page_number: int
    row_count: int
    col_count: int
    non_empty_cell_ratio: float
    headers: tuple[str, ...]
    verified: bool
    notes: str = ""


@dataclass(frozen=True, slots=True)
class ParsedDocumentResult:
    """Output of parsing a regulatory PDF or structured document."""

    doc_id: str
    clauses: list[dict[str, Any]]
    tables: list[ParsedTableAudit]
    extracted_refs: tuple[str, ...]


def make_doc_id(issuer: str, doc_type: str, official_ref: str, issued_on: date) -> str:
    """Generate deterministic slug from official regulatory identifiers (never URL or hash)."""
    slug_ref = re.sub(r"[^a-z0-9]+", "-", official_ref.lower()).strip("-")
    slug_type = re.sub(r"[^a-z0-9]+", "-", doc_type.lower()).strip("-")
    return f"{issuer.lower()}-{slug_type}-{slug_ref[:40]}-{issued_on.isoformat()}"


def chunk_markdown_to_clauses(
    *,
    doc_id: str,
    version: date,
    effective_from: date,
    markdown: str,
    snapshot_tag: str,
    source_url: str,
    applies_to: tuple[str, ...],
    link_only: bool = False,
    tenant_id: str = "public",
    acl: tuple[str, ...] = ("public",),
    classification: str = "public",
) -> list[dict[str, Any]]:
    """Split extracted Markdown into clause-aware chunks preserving printed paragraph paths."""
    if link_only:
        summary = f"Citation-only metadata record for {doc_id}. Verify full text at {source_url}."
        return [
            {
                "clause_id": f"{doc_id}#metadata",
                "doc_id": doc_id,
                "version": version.isoformat(),
                "effective_from": effective_from.isoformat(),
                "superseded_on": None,
                "heading_path": ["Metadata"],
                "page_start": 1,
                "page_end": 1,
                "char_start": 0,
                "char_end": len(summary),
                "char_len": len(summary),
                "text": summary,
                "text_sha256": hashlib.sha256(summary.encode("utf-8")).hexdigest(),
                "official_refs": list(_REF_TOKEN_RE.findall(markdown)),
                "applies_to": list(applies_to),
                "first_seen_snapshot": snapshot_tag,
                "last_seen_snapshot": snapshot_tag,
                "link_only": True,
                "source_url": source_url,
                "tenant_id": tenant_id,
                "acl": list(acl),
                "classification": classification,
                "synthetic": False,
            }
        ]

    lines = markdown.splitlines()
    heading_stack: list[str] = ["Document"]
    clauses: list[dict[str, Any]] = []
    current_label = "1"
    buffer: list[str] = []
    char_cursor = 0
    chunk_start = 0
    seen_ids: dict[str, int] = {}

    def flush() -> None:
        nonlocal buffer, chunk_start
        text = "\n".join(buffer).strip()
        if not text:
            buffer = []
            return
        base_cid = f"{doc_id}#{current_label}"
        count = seen_ids.get(base_cid, 0)
        seen_ids[base_cid] = count + 1
        cid = base_cid if count == 0 else f"{base_cid}.{count}"
        clauses.append(
            {
                "clause_id": cid,
                "doc_id": doc_id,
                "version": version.isoformat(),
                "effective_from": effective_from.isoformat(),
                "superseded_on": None,
                "heading_path": list(heading_stack),
                "page_start": 1 + (chunk_start // 2400),
                "page_end": max(1 + (chunk_start // 2400), 1 + (char_cursor // 2400)),
                "char_start": chunk_start,
                "char_end": char_cursor,
                "char_len": len(text),
                "text": text,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "official_refs": list(dict.fromkeys(_REF_TOKEN_RE.findall(text))),
                "applies_to": list(applies_to),
                "first_seen_snapshot": snapshot_tag,
                "last_seen_snapshot": snapshot_tag,
                "link_only": False,
                "source_url": source_url,
                "tenant_id": tenant_id,
                "acl": list(acl),
                "classification": classification,
                "synthetic": False,
            }
        )
        buffer = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            flush()
            title = stripped.lstrip("#").strip()
            depth = len(stripped) - len(stripped.lstrip("#"))
            heading_stack = heading_stack[: max(0, depth - 1)] + [title]
            chunk_start = char_cursor
        else:
            match = _CLAUSE_NUM_RE.match(stripped)
            if match and len(" ".join(buffer)) >= 120:
                flush()
                current_label = match.group(1).strip(".")
                chunk_start = char_cursor
            elif match and not buffer:
                current_label = match.group(1).strip(".")
            buffer.append(line)
        char_cursor += len(line) + 1

    flush()
    return clauses


def parse_pdf_with_docling(
    pdf_path: Path,
    *,
    doc_id: str,
    version: date,
    effective_from: date,
    snapshot_tag: str,
    source_url: str,
    applies_to: tuple[str, ...],
    link_only: bool = False,
) -> ParsedDocumentResult:
    """Parse a PDF using Docling (isolated to offline ingestion) with annexure table auditing."""
    docling_base = importlib.import_module("docling.datamodel.base_models")
    docling_opts = importlib.import_module("docling.datamodel.pipeline_options")
    docling_conv = importlib.import_module("docling.document_converter")
    InputFormat = docling_base.InputFormat  # noqa: N806
    PdfPipelineOptions = docling_opts.PdfPipelineOptions  # noqa: N806
    DocumentConverter = docling_conv.DocumentConverter  # noqa: N806
    PdfFormatOption = docling_conv.PdfFormatOption  # noqa: N806

    pipeline_opts = PdfPipelineOptions()
    pipeline_opts.do_ocr = False
    pipeline_opts.do_table_structure = True
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
    )
    conv = converter.convert(str(pdf_path))
    doc = conv.document
    markdown = doc.export_to_markdown()

    tables: list[ParsedTableAudit] = []
    for idx, tbl in enumerate(getattr(doc, "tables", ())):
        df = tbl.export_to_dataframe(doc=doc)
        rows = int(df.shape[0])
        cols = int(df.shape[1])
        total_cells = max(1, rows * cols)
        non_empty = int(df.astype(str).map(lambda x: bool(x.strip() and x.strip() != "nan")).sum().sum())
        ratio = round(non_empty / total_cells, 4)
        prov = getattr(tbl, "prov", [])
        page_no = int(getattr(prov[0], "page_no", 1)) if prov else 1
        headers = tuple(str(col) for col in df.columns.tolist())
        tables.append(
            ParsedTableAudit(
                doc_id=doc_id,
                table_index=idx + 1,
                page_number=page_no,
                row_count=rows,
                col_count=cols,
                non_empty_cell_ratio=ratio,
                headers=headers,
                verified=rows >= 1 and cols >= 2 and ratio >= 0.5,
                notes="Docling table structure check",
            )
        )

    clauses = chunk_markdown_to_clauses(
        doc_id=doc_id,
        version=version,
        effective_from=effective_from,
        markdown=markdown,
        snapshot_tag=snapshot_tag,
        source_url=source_url,
        applies_to=applies_to,
        link_only=link_only,
    )
    refs = tuple(dict.fromkeys(_REF_TOKEN_RE.findall(markdown)))
    return ParsedDocumentResult(doc_id=doc_id, clauses=clauses, tables=tables, extracted_refs=refs)


def render_table_audit_markdown(audits: list[ParsedTableAudit]) -> str:
    """Render docs/table-audit.md summarizing verified annexure tables."""
    verified_count = sum(1 for a in audits if a.verified)
    lines = [
        "# Annexure Table Parsing Audit",
        "",
        f"Total audited tables: **{len(audits)}** | Verified passing structural checks: **{verified_count}**",
        "",
        "| # | Document ID | Page | Rows | Cols | Fill Ratio | Status | Notes |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for i, a in enumerate(audits, start=1):
        status = "PASS" if a.verified else "REVIEW"
        lines.append(
            f"| {i} | `{a.doc_id}` | {a.page_number} | {a.row_count} | {a.col_count} | "
            f"{a.non_empty_cell_ratio:.2f} | {status} | {a.notes} |"
        )
    lines.append("")
    return "\n".join(lines)
