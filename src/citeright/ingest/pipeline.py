"""End-to-end polite corpus ingestion pipeline (fetch -> Docling parse -> lineage -> C1)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from citeright.config import REPO_ROOT
from citeright.ingest.fetcher import BlockedByAntiBotError, NonPdfResponseError, PoliteFetcher
from citeright.ingest.fixtures import write_c1_fixtures
from citeright.ingest.parser import (
    ParsedDocumentResult,
    ParsedTableAudit,
    make_doc_id,
    parse_pdf_with_docling,
    render_table_audit_markdown,
)
from citeright.ingest.supersession import LineageEdge, build_clause_versions, extract_lineage_hints
from citeright.ingest.tenants import build_synthetic_tenants

_RBI_PDF_LINK_RE = re.compile(
    r'href=["\'](https?://rbidocs\.rbi\.org\.in/[^"\']+\.pdf)["\'][^>]*>([^<]*)',
    re.IGNORECASE,
)


async def run_live_portal_discovery(
    sources_path: Path,
    *,
    raw_dir: Path,
    snapshot_tag: str,
    max_rbi_pdfs: int = 40,
    target_min_tables: int = 35,
    min_rbi_docs: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[LineageEdge], list[ParsedTableAudit], int, list[str]]:
    """Politely fetch RBI Master Directions PDFs (<= 1 req/s), parse with Docling, and audit tables."""
    cfg = await asyncio.to_thread(lambda: yaml.safe_load(sources_path.read_text(encoding="utf-8")))
    policy = cfg["fetch_policy"]
    fetcher = PoliteFetcher(
        raw_dir,
        requests_per_second=float(policy.get("requests_per_second", 1.0)),
        user_agent=str(policy.get("user_agent", "CiteRight/0.1")),
        timeout_seconds=float(policy.get("timeout_seconds", 25.0)),
    )

    portal = cfg["portals"]["rbi_master_directions"]
    parsed_cache_dir = raw_dir / "parsed"
    parsed_cache_dir.mkdir(parents=True, exist_ok=True)

    docs: list[dict[str, Any]] = []
    clauses: list[dict[str, Any]] = []
    audits: list[ParsedTableAudit] = []
    edges: list[LineageEdge] = []
    blocked_notes: list[str] = []
    seen_doc_ids: set[str] = set()
    fresh_parses = 0
    now_iso = datetime.now(UTC).isoformat()
    today = date.today()

    async def _ingest_local_pdf(
        pdf_path: Path,
        sha256: str,
        doc_id: str,
        official_ref: str,
        clean_title: str,
        source_url: str,
    ) -> None:
        nonlocal fresh_parses
        cache_file = parsed_cache_dir / f"{sha256}.json"
        if cache_file.exists():
            cached_data = await asyncio.to_thread(lambda p=cache_file: json.loads(p.read_text(encoding="utf-8")))
            parsed = ParsedDocumentResult(
                doc_id=doc_id,
                clauses=list(cached_data["clauses"]),
                tables=[
                    ParsedTableAudit(
                        doc_id=str(t["doc_id"]),
                        table_index=int(t["table_index"]),
                        page_number=int(t["page_number"]),
                        row_count=int(t["row_count"]),
                        col_count=int(t["col_count"]),
                        non_empty_cell_ratio=float(t["non_empty_cell_ratio"]),
                        headers=tuple(t["headers"]),
                        verified=bool(t["verified"]),
                        notes=str(t["notes"]),
                    )
                    for t in cached_data["tables"]
                ],
                extracted_refs=tuple(cached_data["extracted_refs"]),
            )
        else:
            parsed = await asyncio.to_thread(
                parse_pdf_with_docling,
                pdf_path,
                doc_id=doc_id,
                version=today,
                effective_from=today,
                snapshot_tag=snapshot_tag,
                source_url=source_url,
                applies_to=("commercial_bank", "nbfc"),
                link_only=False,
            )
            fresh_parses += 1
            await asyncio.to_thread(
                lambda p=cache_file, res=parsed: p.write_text(
                    json.dumps(
                        {
                            "clauses": res.clauses,
                            "tables": [asdict(t) for t in res.tables],
                            "extracted_refs": list(res.extracted_refs),
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            )

        audits.extend(parsed.tables)
        clauses.extend(parsed.clauses)
        for rel, target_ref in extract_lineage_hints(" ".join(c["text"] for c in parsed.clauses[:5])):
            edges.append(
                LineageEdge(
                    source_doc_id=doc_id,
                    target_doc_id=target_ref,
                    relation_type=rel,
                    effective_from=today,
                    snapshot_tag=snapshot_tag,
                )
            )
        docs.append(
            {
                "doc_id": doc_id,
                "version": today.isoformat(),
                "issuer": "RBI",
                "doc_type": "master_direction",
                "title": clean_title,
                "official_ref": official_ref,
                "issued_on": today.isoformat(),
                "effective_from": today.isoformat(),
                "superseded_on": None,
                "supersedes": [],
                "superseded_by": None,
                "amended_by": [],
                "applies_to": ["commercial_bank", "nbfc"],
                "language": "en",
                "source_url": source_url,
                "fetched_at": now_iso,
                "sha256": sha256,
                "terms_note": str(portal["terms_note"]),
                "redistribution": "allowed",
                "link_only": False,
                "tenant_id": "public",
                "acl": ["public"],
                "classification": "public",
                "synthetic": False,
            }
        )

    local_pdfs = await asyncio.to_thread(
        lambda: [
            (p, hashlib.sha256(raw).hexdigest())
            for p in sorted(raw_dir.glob("*.pdf"))
            if (raw := p.read_bytes()).lstrip().startswith(b"%PDF-")
        ]
    )
    for local_pdf, sha in local_pdfs:
        doc_id = local_pdf.stem
        if doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)
        await _ingest_local_pdf(
            local_pdf,
            sha,
            doc_id=doc_id,
            official_ref=f"RBI/LOCAL/{doc_id[:24]}",
            clean_title=f"RBI Master Direction ({doc_id})",
            source_url=str(portal["url"]),
        )
        verified_tables = sum(1 for a in audits if a.verified)
        if len(docs) >= min_rbi_docs and verified_tables >= target_min_tables:
            return docs, clauses, edges, audits, fresh_parses, blocked_notes

    try:
        index_art = await fetcher.fetch_bytes(
            portal["url"], filename="rbi_master_directions.html", expect_pdf=False
        )
        html = await asyncio.to_thread(lambda: index_art.local_path.read_text(encoding="utf-8", errors="ignore"))
        discovered = _RBI_PDF_LINK_RE.findall(html)[:max_rbi_pdfs]
    except (BlockedByAntiBotError, httpx.HTTPError) as exc:
        blocked_notes.append(f"Index fetch blocked or failed: {exc}")
        discovered = []

    for idx, (pdf_url, raw_title) in enumerate(discovered, start=1):
        clean_title = " ".join(raw_title.split()) or f"RBI Master Direction {idx}"
        official_ref = f"RBI/MD/{today.year}/{idx:03d}"
        doc_id = make_doc_id("RBI", "master_direction", official_ref, today)
        if doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)

        pdf_name = f"{doc_id}.pdf"
        try:
            art = await fetcher.fetch_bytes(pdf_url, filename=pdf_name, expect_pdf=True)
        except BlockedByAntiBotError as exc:
            blocked_notes.append(str(exc))
            break
        except (NonPdfResponseError, httpx.HTTPError) as exc:
            blocked_notes.append(str(exc))
            continue

        await _ingest_local_pdf(
            art.local_path,
            art.sha256,
            doc_id=doc_id,
            official_ref=official_ref,
            clean_title=clean_title,
            source_url=pdf_url,
        )
        verified_tables = sum(1 for a in audits if a.verified)
        if len(docs) >= min_rbi_docs and verified_tables >= target_min_tables:
            break

    return docs, clauses, edges, audits, fresh_parses, blocked_notes


def run_ingestion_sync(
    *,
    sources_path: str = "configs/sources.yaml",
    snapshot_tag: str | None = None,
    offline_fixtures: bool = False,
) -> int:
    """Run offline fixture rebuild or live RBI/SEBI polite ingestion into data/snapshots/."""
    write_c1_fixtures()
    if offline_fixtures:
        print("[ingest] Refreshed committed C1 fixture snapshots v1 and v2.")
        return 0

    tag = snapshot_tag or f"corpus-{date.today().isoformat()}"
    raw_dir = REPO_ROOT / "data/raw"
    snap_dir = REPO_ROOT / "data/snapshots" / tag
    snap_dir.mkdir(parents=True, exist_ok=True)

    docs, raw_clauses, edges, audits, fresh_parses, blocked_notes = asyncio.run(
        run_live_portal_discovery(
            Path(sources_path),
            raw_dir=raw_dir,
            snapshot_tag=tag,
        )
    )
    ten_docs, ten_clauses, ten_meta = build_synthetic_tenants(tag)
    valid_doc_ids = {d["doc_id"] for d in docs}
    clean_edges = [e for e in edges if e.target_doc_id in valid_doc_ids]
    all_clauses = build_clause_versions(raw_clauses + ten_clauses, clean_edges)

    manifest = {
        "schema_version": "1.0.0",
        "snapshot_tag": tag,
        "generated_at": datetime.now(UTC).isoformat(),
        "documents": docs + ten_docs,
        "lineage": [
            {
                "source_doc_id": e.source_doc_id,
                "target_doc_id": e.target_doc_id,
                "relation_type": e.relation_type,
                "effective_from": e.effective_from.isoformat(),
                "affected_clauses": list(e.affected_clauses),
                "evidence_note": e.evidence_note,
            }
            for e in clean_edges
        ],
        "clauses": [
            {
                "clause_id": c["clause_id"],
                "doc_id": c["doc_id"],
                "version": c["version"],
                "effective_from": c["effective_from"],
                "superseded_on": c["superseded_on"],
                "heading_path": c["heading_path"],
                "page_start": c["page_start"],
                "page_end": c["page_end"],
                "char_start": c["char_start"],
                "char_end": c["char_end"],
                "char_len": c["char_len"],
                "text_sha256": c["text_sha256"],
                "first_seen_snapshot": c["first_seen_snapshot"],
                "last_seen_snapshot": c["last_seen_snapshot"],
                "link_only": c["link_only"],
            }
            for c in all_clauses
        ],
        "tenants": ten_meta,
    }
    manifest_path = snap_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    clauses_path = snap_dir / "clauses.jsonl"
    clauses_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in all_clauses) + "\n",
        encoding="utf-8",
    )
    (snap_dir / "checksums.txt").write_text(
        f"{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  manifest.json\n",
        encoding="utf-8",
    )
    if audits:
        audit_md = render_table_audit_markdown(audits)
        (REPO_ROOT / "docs/table-audit.md").write_text(audit_md, encoding="utf-8")
    elif blocked_notes:
        notes_md = "\n".join(f"- {note}" for note in blocked_notes)
        (REPO_ROOT / "docs/table-audit.md").write_text(
            "\n".join(
                [
                    "# Annexure Table Parsing Audit",
                    "",
                    "Total audited tables: **0** | Verified passing structural checks: **0**",
                    "",
                    "## External Portal Status (Anti-Bot / CAPTCHA Gate)",
                    "",
                    notes_md,
                    "",
                    "Place manually downloaded public RBI `.pdf` files in `data/raw/` and re-run `make data` to execute Docling table verification locally without automated gate bypassing.",
                    "",
                ]
            ),
            encoding="utf-8",
        )
    verified_count = sum(1 for a in audits if a.verified)
    if blocked_notes and not docs:
        print(f"[ingest] BLOCKED: {'; '.join(blocked_notes)}")
        return 2
    print(
        f"[ingest] Built snapshot {tag}: {len(docs)} public docs, {fresh_parses} fresh parses, "
        f"{verified_count}/{len(audits)} verified annexure tables."
    )
    return 0
