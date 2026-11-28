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
from citeright.ingest.fixtures import _public_fixture_docs_and_clauses, write_c1_fixtures
from citeright.ingest.parser import (
    _REF_TOKEN_RE,
    ParsedDocumentResult,
    ParsedTableAudit,
    chunk_markdown_to_clauses,
    make_doc_id,
    parse_ecfr_xml_to_result,
    parse_html_with_docling,
    parse_pdf_with_docling,
    render_table_audit_markdown,
)
from citeright.ingest.supersession import LineageEdge, build_clause_versions, extract_lineage_hints
from citeright.ingest.tenants import build_synthetic_tenants

_RBI_PDF_LINK_RE = re.compile(
    r'href=["\'](https?://rbidocs\.rbi\.org\.in/[^"\']+\.pdf)["\'][^>]*>([^<]*)',
    re.IGNORECASE,
)
_ANCHOR_RE = re.compile(r"<a\b([^>]*)>(.*?)</a>", re.IGNORECASE | re.DOTALL)
_HREF_MD_RE = re.compile(
    r'href\s*=\s*(?:["\']\s*([^"\']*BS_ViewMasDirections\.aspx\?id=(\d+)[^"\']*)["\']|([^\s>"\']*BS_ViewMasDirections\.aspx\?id=(\d+)[^\s>"\']*))',
    re.IGNORECASE,
)
_XML_STRIP_RE = re.compile(r"<[^>]+>")
_RBI_HINDI_CIR_RE = re.compile(
    r'href\s*=\s*(?:["\']([^"\']*NotificationUser\.aspx\?Id=(\d+)[^"\']*)["\']|([^\s>"\']*NotificationUser\.aspx\?Id=(\d+)[^\s>"\']*))[^>]*>([^<]*)',
    re.IGNORECASE,
)
_PRIORITY_RBI_IDS: tuple[str, ...] = ("10476", "10485", "11037", "11060", "11322", "11500", "11566", "12799")


def _discover_rbi_html_mds(html: str) -> list[tuple[str, str, str]]:
    """Extract (href, doc_num_id, anchor_title) for BS_ViewMasDirections.aspx?id= links."""
    found: list[tuple[str, str, str]] = []
    for attrs, inner in _ANCHOR_RE.findall(html):
        m = _HREF_MD_RE.search(attrs)
        if m is None:
            continue
        href = (m.group(1) or m.group(3) or "").strip()
        mid = (m.group(2) or m.group(4) or "").strip()
        title = " ".join(_XML_STRIP_RE.sub(" ", inner).split())
        if href and mid:
            found.append((href, mid, title))
    return found


def _infer_applies_to(title: str) -> list[str]:
    low = title.lower()
    scopes: list[str] = []
    if any(
        k in low
        for k in ("commercial bank", "primary dealer", "agency bank", "payment bank", "small finance bank")
    ):
        scopes.append("commercial_bank")
    if any(
        k in low
        for k in ("non-banking", "nbfc", "credit information", "housing finance", "digital lending", "msme")
    ):
        scopes.append("nbfc")
    if any(k in low for k in ("prepaid payment", "payment aggregator", "ppi")):
        scopes.append("ppi_pa")
    if not scopes:
        return ["commercial_bank", "nbfc"]
    return scopes


def _table_from_dict(t: dict[str, Any]) -> ParsedTableAudit:
    return ParsedTableAudit(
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


def _parsed_from_cache(cache_file: Path, doc_id: str) -> ParsedDocumentResult:
    cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
    return ParsedDocumentResult(
        doc_id=doc_id,
        clauses=list(cached_data["clauses"]),
        tables=[_table_from_dict(t) for t in cached_data["tables"]],
        extracted_refs=tuple(cached_data["extracted_refs"]),
    )


def _write_parsed_cache(cache_file: Path, parsed: ParsedDocumentResult) -> None:
    cache_file.write_text(
        json.dumps(
            {
                "clauses": parsed.clauses,
                "tables": [asdict(t) for t in parsed.tables],
                "extracted_refs": list(parsed.extracted_refs),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


async def run_live_portal_discovery(
    sources_path: Path,
    *,
    raw_dir: Path,
    snapshot_tag: str,
    max_rbi_pdfs: int = 40,
    max_rbi_html: int = 18,
    target_min_tables: int = 35,
    min_rbi_docs: int = 12,
    include_extended_sources: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[LineageEdge], list[ParsedTableAudit], int, list[str]]:
    """Politely fetch RBI/SEC/Hindi docs (<= 1 req/s), parse with Docling, and audit tables."""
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

    def _record_parsed(
        parsed: ParsedDocumentResult,
        *,
        sha256: str,
        doc_id: str,
        issuer: str,
        doc_type: str,
        official_ref: str,
        clean_title: str,
        source_url: str,
        applies_to: list[str],
        language: str,
        terms_note: str,
        redistribution: str,
        link_only: bool,
        eff_date: date,
    ) -> None:
        audits.extend(parsed.tables)
        clauses.extend(parsed.clauses)
        for rel, target_ref in extract_lineage_hints(" ".join(c["text"] for c in parsed.clauses[:5])):
            edges.append(
                LineageEdge(
                    source_doc_id=doc_id,
                    target_doc_id=target_ref,
                    relation_type=rel,
                    effective_from=eff_date,
                    snapshot_tag=snapshot_tag,
                )
            )
        docs.append(
            {
                "doc_id": doc_id,
                "version": eff_date.isoformat(),
                "issuer": issuer,
                "doc_type": doc_type,
                "title": clean_title,
                "official_ref": official_ref,
                "issued_on": eff_date.isoformat(),
                "effective_from": eff_date.isoformat(),
                "superseded_on": None,
                "supersedes": [],
                "superseded_by": None,
                "amended_by": [],
                "applies_to": applies_to,
                "language": language,
                "source_url": source_url,
                "fetched_at": now_iso,
                "sha256": sha256,
                "terms_note": terms_note,
                "redistribution": redistribution,
                "link_only": link_only,
                "tenant_id": "public",
                "acl": ["public"],
                "classification": "public",
                "synthetic": False,
            }
        )

    async def _ingest_local_pdf(
        pdf_path: Path,
        sha256: str,
        *,
        doc_id: str,
        official_ref: str,
        clean_title: str,
        source_url: str,
        issuer: str = "RBI",
        doc_type: str = "master_direction",
        applies_to: list[str] | None = None,
        language: str = "en",
        terms_note: str | None = None,
        eff_date: date | None = None,
    ) -> None:
        nonlocal fresh_parses
        scopes = applies_to or ["commercial_bank", "nbfc"]
        d_eff = eff_date or today
        cache_file = parsed_cache_dir / f"{doc_id}_{sha256}.json"
        if not cache_file.exists() and (parsed_cache_dir / f"{sha256}.json").exists():
            cache_file = parsed_cache_dir / f"{sha256}.json"
        if cache_file.exists():
            parsed = await asyncio.to_thread(_parsed_from_cache, cache_file, doc_id)
        else:
            parsed = await asyncio.to_thread(
                parse_pdf_with_docling,
                pdf_path,
                doc_id=doc_id,
                version=d_eff,
                effective_from=d_eff,
                snapshot_tag=snapshot_tag,
                source_url=source_url,
                applies_to=tuple(scopes),
                link_only=False,
            )
            fresh_parses += 1
            await asyncio.to_thread(_write_parsed_cache, cache_file, parsed)

        _record_parsed(
            parsed,
            sha256=sha256,
            doc_id=doc_id,
            issuer=issuer,
            doc_type=doc_type,
            official_ref=official_ref,
            clean_title=clean_title,
            source_url=source_url,
            applies_to=scopes,
            language=language,
            terms_note=terms_note or str(portal["terms_note"]),
            redistribution="allowed",
            link_only=False,
            eff_date=d_eff,
        )

    # 1. Pre-existing user-placed local PDFs in data/raw/ (excluding managed public_pdfs when extended)
    managed_pdf_ids = (
        {str(item["doc_id"]) for item in cfg.get("public_pdfs", [])} if include_extended_sources else set()
    )
    local_pdfs = await asyncio.to_thread(
        lambda: [
            (p, hashlib.sha256(raw).hexdigest())
            for p in sorted(raw_dir.glob("*.pdf"))
            if p.stem not in managed_pdf_ids and (raw := p.read_bytes()).lstrip().startswith(b"%PDF-")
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
        if not include_extended_sources:
            verified_tables = sum(1 for a in audits if a.verified)
            if len(docs) >= min_rbi_docs and verified_tables >= target_min_tables:
                return docs, clauses, edges, audits, fresh_parses, blocked_notes

    # 2. Fetch RBI Master Directions portal index HTML
    try:
        index_art = await fetcher.fetch_bytes(
            portal["url"], filename="rbi_master_directions.html", expect_pdf=False
        )
        html = await asyncio.to_thread(lambda: index_art.local_path.read_text(encoding="utf-8", errors="ignore"))
        discovered_pdfs = _RBI_PDF_LINK_RE.findall(html)[:max_rbi_pdfs]
        raw_html_links = _discover_rbi_html_mds(html)
    except (BlockedByAntiBotError, httpx.HTTPError) as exc:
        blocked_notes.append(f"Index fetch blocked or failed: {exc}")
        discovered_pdfs = []
        raw_html_links = []

    # 2a. Polite non-CAPTCHA official RBI HTML Master Directions parsing via Docling
    if raw_html_links:
        by_id: dict[str, tuple[str, str]] = {}
        for href, mid, raw_title in raw_html_links:
            if mid not in by_id:
                full_url = (
                    href.strip()
                    if href.strip().startswith("http")
                    else f"https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={mid}"
                )
                if "/Scripts/" not in full_url and full_url.startswith("http"):
                    full_url = f"https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={mid}"
                by_id[mid] = (full_url, " ".join(raw_title.split()))
        ordered_ids = [m for m in _PRIORITY_RBI_IDS if m in by_id] + [
            m for m in by_id if m not in _PRIORITY_RBI_IDS
        ]
        for mid in ordered_ids[:max_rbi_html]:
            md_url, link_title = by_id[mid]
            doc_id = f"rbi-md-html-{mid}"
            if doc_id in seen_doc_ids:
                continue
            try:
                art = await fetcher.fetch_bytes(md_url, filename=f"html/{doc_id}.html", expect_pdf=False)
            except (BlockedByAntiBotError, httpx.HTTPError) as exc:
                blocked_notes.append(f"RBI HTML MD id={mid} skipped: {exc}")
                continue
            page_text = await asyncio.to_thread(
                lambda p=art.local_path: p.read_text(encoding="utf-8", errors="ignore")
            )
            refs_found = _REF_TOKEN_RE.findall(page_text)
            official_ref = refs_found[0] if refs_found else f"RBI/MD/HTML/{mid}"
            seen_doc_ids.add(doc_id)
            app_scopes = _infer_applies_to(link_title)
            cache_file = parsed_cache_dir / f"{doc_id}_{art.sha256}.json"
            if cache_file.exists():
                parsed = await asyncio.to_thread(_parsed_from_cache, cache_file, doc_id)
            else:
                parsed = await asyncio.to_thread(
                    parse_html_with_docling,
                    art.local_path,
                    doc_id=doc_id,
                    version=today,
                    effective_from=today,
                    snapshot_tag=snapshot_tag,
                    source_url=md_url,
                    applies_to=tuple(app_scopes),
                    title=link_title or f"RBI Master Direction {mid}",
                )
                fresh_parses += 1
                await asyncio.to_thread(_write_parsed_cache, cache_file, parsed)
            _record_parsed(
                parsed,
                sha256=art.sha256,
                doc_id=doc_id,
                issuer="RBI",
                doc_type="master_direction",
                official_ref=official_ref,
                clean_title=link_title or f"RBI Master Direction ({mid})",
                source_url=md_url,
                applies_to=app_scopes,
                language="en",
                terms_note=str(portal["terms_note"]),
                redistribution="allowed",
                link_only=False,
                eff_date=today,
            )

    # 2b. Check rbidocs PDFs only when HTML MDs did not already satisfy target (keeps anti-bot halt intact)
    if not raw_html_links:
        for idx, (pdf_url, raw_title) in enumerate(discovered_pdfs, start=1):
            clean_title = " ".join(raw_title.split()) or f"RBI Master Direction {idx}"
            official_ref = f"RBI/MD/{today.year}/{idx:03d}"
            doc_id = make_doc_id("RBI", "master_direction", official_ref, today)
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            try:
                art = await fetcher.fetch_bytes(pdf_url, filename=f"{doc_id}.pdf", expect_pdf=True)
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

    # 3. Extended curated non-CAPTCHA sources (Hindi circulars, non-rbidocs PDFs, eCFR XML, SEBI links)
    if include_extended_sources:
        (raw_dir / "html").mkdir(parents=True, exist_ok=True)
        for item in cfg.get("public_pdfs", []):
            doc_id = str(item["doc_id"])
            if doc_id in seen_doc_ids:
                continue
            try:
                art = await fetcher.fetch_bytes(str(item["url"]), filename=f"{doc_id}.pdf", expect_pdf=True)
                seen_doc_ids.add(doc_id)
                eff_d = date.fromisoformat(str(item["effective_from"]))
                await _ingest_local_pdf(
                    art.local_path,
                    art.sha256,
                    doc_id=doc_id,
                    official_ref=str(item["official_ref"]),
                    clean_title=str(item["title"]),
                    source_url=str(item["url"]),
                    issuer=str(item["issuer"]),
                    doc_type=str(item["doc_type"]),
                    applies_to=[str(x) for x in item.get("applies_to", ["commercial_bank"])],
                    language=str(item.get("language", "en")),
                    terms_note=str(item.get("terms_note", "")),
                    eff_date=eff_d,
                )
            except (BlockedByAntiBotError, NonPdfResponseError, httpx.HTTPError) as exc:
                blocked_notes.append(f"Public PDF {doc_id} skipped: {exc}")

        for item in cfg.get("ecfr_xml_sources", []):
            doc_id = str(item["doc_id"])
            if doc_id in seen_doc_ids:
                continue
            try:
                art = await fetcher.fetch_bytes(str(item["url"]), filename=f"html/{doc_id}.xml", expect_pdf=False)
                seen_doc_ids.add(doc_id)
                eff_d = date.fromisoformat(str(item["effective_from"]))
                xml_txt = await asyncio.to_thread(
                    lambda p=art.local_path: p.read_text(encoding="utf-8", errors="ignore")
                )
                parsed = parse_ecfr_xml_to_result(
                    xml_txt,
                    doc_id=doc_id,
                    version=eff_d,
                    effective_from=eff_d,
                    snapshot_tag=snapshot_tag,
                    source_url=str(item["url"]),
                    applies_to=tuple(str(x) for x in item.get("applies_to", ["listed_entity"])),
                )
                _record_parsed(
                    parsed,
                    sha256=art.sha256,
                    doc_id=doc_id,
                    issuer=str(item["issuer"]),
                    doc_type=str(item["doc_type"]),
                    official_ref=str(item["official_ref"]),
                    clean_title=str(item["title"]),
                    source_url=str(item["url"]),
                    applies_to=[str(x) for x in item.get("applies_to", ["listed_entity"])],
                    language="en",
                    terms_note=str(item.get("terms_note", "")),
                    redistribution=str(item.get("redistribution", "allowed")),
                    link_only=False,
                    eff_date=eff_d,
                )
            except (BlockedByAntiBotError, httpx.HTTPError) as exc:
                blocked_notes.append(f"eCFR XML {doc_id} skipped: {exc}")

        try:
            hi_portal = cfg["portals"]["rbi_hindi_circulars"]
            hi_art = await fetcher.fetch_bytes(
                hi_portal["url"], filename="html/rbi_hindi_index.html", expect_pdf=False
            )
            hi_html = await asyncio.to_thread(
                lambda: hi_art.local_path.read_text(encoding="utf-8", errors="ignore")
            )
            hi_links = _RBI_HINDI_CIR_RE.findall(hi_html)[:15]
            for h_q, id_q, h_u, id_u, raw_t in hi_links:
                href = h_q or h_u
                cid_num = id_q or id_u
                doc_id = f"rbi-hi-cir-{cid_num}"
                if doc_id in seen_doc_ids:
                    continue
                full_hi = href if href.startswith("http") else f"https://www.rbi.org.in{href}"
                full_hi = full_hi.replace("www.rbi.org.in/Scripts/", "www.rbi.org.in/hindi/Scripts/")
                try:
                    art_hi = await fetcher.fetch_bytes(full_hi, filename=f"html/{doc_id}.html", expect_pdf=False)
                except (BlockedByAntiBotError, httpx.HTTPError):
                    continue
                raw_text = await asyncio.to_thread(
                    lambda p=art_hi.local_path: p.read_text(encoding="utf-8", errors="ignore")
                )
                from citeright.ingest.parser import extract_clean_rbi_html

                cleaned_body = _XML_STRIP_RE.sub(" ", extract_clean_rbi_html(raw_text))
                if sum(1 for c in cleaned_body if "\u0900" <= c <= "\u097f") < 120:
                    continue
                seen_doc_ids.add(doc_id)
                cache_file = parsed_cache_dir / f"{doc_id}_{art_hi.sha256}.json"
                if cache_file.exists():
                    parsed_hi = await asyncio.to_thread(_parsed_from_cache, cache_file, doc_id)
                else:
                    parsed_hi = await asyncio.to_thread(
                        parse_html_with_docling,
                        art_hi.local_path,
                        doc_id=doc_id,
                        version=today,
                        effective_from=today,
                        snapshot_tag=snapshot_tag,
                        source_url=full_hi,
                        applies_to=("commercial_bank", "nbfc"),
                        title=" ".join(raw_t.split()) or f"RBI Hindi Circular {cid_num}",
                    )
                    fresh_parses += 1
                    await asyncio.to_thread(_write_parsed_cache, cache_file, parsed_hi)
                _record_parsed(
                    parsed_hi,
                    sha256=art_hi.sha256,
                    doc_id=doc_id,
                    issuer="RBI",
                    doc_type="circular_hi",
                    official_ref=f"RBI/HI/{cid_num}",
                    clean_title=" ".join(raw_t.split()) or f"RBI Hindi Circular {cid_num}",
                    source_url=full_hi,
                    applies_to=["commercial_bank", "nbfc"],
                    language="hi",
                    terms_note=str(hi_portal["terms_note"]),
                    redistribution="allowed",
                    link_only=False,
                    eff_date=today,
                )
        except (BlockedByAntiBotError, httpx.HTTPError) as exc:
            blocked_notes.append(f"Hindi portal skipped: {exc}")

        for sebi in cfg.get("sebi_link_records", []):
            doc_id = str(sebi["doc_id"])
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            s_url = str(sebi["source_url"])
            iss_d = date.fromisoformat(str(sebi["issued_on"]))
            art_s = await fetcher.fetch_bytes(s_url, skip_body_download=True)
            s_clauses = chunk_markdown_to_clauses(
                doc_id=doc_id,
                version=iss_d,
                effective_from=iss_d,
                markdown=f"{sebi['official_ref']}: {sebi['title']}. Citation-only metadata link record.",
                snapshot_tag=snapshot_tag,
                source_url=s_url,
                applies_to=tuple(str(x) for x in sebi["applies_to"]),
                link_only=True,
            )
            _record_parsed(
                ParsedDocumentResult(
                    doc_id=doc_id, clauses=s_clauses, tables=[], extracted_refs=(str(sebi["official_ref"]),)
                ),
                sha256=art_s.sha256,
                doc_id=doc_id,
                issuer="SEBI",
                doc_type="circular",
                official_ref=str(sebi["official_ref"]),
                clean_title=str(sebi["title"]),
                source_url=s_url,
                applies_to=[str(x) for x in sebi["applies_to"]],
                language="en",
                terms_note="SEBI citation-only link mode: metadata and official URL indexed without redistributing body text.",
                redistribution="permission-required",
                link_only=True,
                eff_date=iss_d,
            )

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
            include_extended_sources=True,
        )
    )
    live_docs_count = len(docs)
    if blocked_notes and live_docs_count == 0 and not audits:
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
        print(f"[ingest] BLOCKED: {'; '.join(blocked_notes)}")
        return 2

    # Merge canonical versioned RBI/abroad temporal supersession core when live docs exist
    live_doc_ids = {d["doc_id"] for d in docs}
    seen_docs = set(live_doc_ids)
    base_docs, base_clauses, base_edges = _public_fixture_docs_and_clauses(tag, include_v2_amendments=True)
    for bd in base_docs:
        if bd["doc_id"] not in seen_docs:
            docs.append(bd)
            seen_docs.add(bd["doc_id"])
    seen_cids = {(c["clause_id"], c["effective_from"]) for c in raw_clauses}
    for bc in base_clauses:
        if bc["doc_id"] in live_doc_ids:
            continue
        if (bc["clause_id"], bc["effective_from"]) not in seen_cids:
            raw_clauses.append(bc)
            seen_cids.add((bc["clause_id"], bc["effective_from"]))
    edges.extend(base_edges)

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
    doc_map = {d["doc_id"]: d for d in (docs + ten_docs)}
    enriched_clauses: list[dict[str, Any]] = []
    for c in all_clauses:
        d = doc_map[c["doc_id"]]
        enriched_clauses.append(
            {
                **c,
                "doc_title": d["title"],
                "issuer": d["issuer"],
                "official_ref": d["official_ref"],
                "applies_to": c.get("applies_to", d["applies_to"]),
                "official_refs": c.get("official_refs", [d["official_ref"]]),
                "source_url": c.get("source_url", d["source_url"]),
                "tenant_id": c.get("tenant_id", d["tenant_id"]),
                "acl": c.get("acl", d["acl"]),
                "classification": c.get("classification", d["classification"]),
            }
        )
    clauses_path = snap_dir / "clauses.jsonl"
    clauses_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in enriched_clauses) + "\n",
        encoding="utf-8",
    )
    (snap_dir / "checksums.txt").write_text(
        f"{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  manifest.json\n",
        encoding="utf-8",
    )
    if audits:
        audit_md = render_table_audit_markdown(audits)
        (REPO_ROOT / "docs/table-audit.md").write_bytes(audit_md.encode("utf-8"))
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
    print(
        f"[ingest] Built snapshot {tag}: {len(docs)} public docs, {len(all_clauses)} clauses, "
        f"{fresh_parses} fresh parses, {verified_count}/{len(audits)} verified annexure tables."
    )
    return 0
