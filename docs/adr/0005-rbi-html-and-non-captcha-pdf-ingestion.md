# ADR-0005: Official RBI HTML Master Directions and Non-CAPTCHA PDF Ingestion

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

The RBI Master Directions index (`https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx`) links binary PDF files hosted on `rbidocs.rbi.org.in` behind an interactive anti-bot audio CAPTCHA gate (`BlockedByAntiBotError`). Automated scraping must never bypass CAPTCHAs. At the same time, the main `www.rbi.org.in` portal publishes the full official Master Direction text and structured annexure HTML tables at `BS_ViewMasDirections.aspx?id=<doc>` without anti-bot interstitials, and several public regulatory PDFs (e.g., RBI Hindi `www.rbi.org.in/hindi1/...` documents and US federal SEC final rule PDFs on `sec.gov`) plus eCFR XML serve cleanly with `%PDF-` / XML payloads.

## Decision

Extend offline ingestion (`src/citeright/ingest/parser.py` and `src/citeright/ingest/pipeline.py`) with:
1. A clean DOM extractor (`extract_clean_rbi_html`) paired with `parse_html_with_docling` (`InputFormat.HTML`) so RBI Master Directions HTML pages flow through the same Docling clause chunker and DataFrame table structural audit (`docs/table-audit.md`) as PDFs.
2. Continued support for `parse_pdf_with_docling` (`InputFormat.PDF`) for local user-placed PDFs under `data/raw/` and non-CAPTCHA public PDFs (`configs/sources.yaml`).
3. Strict halt without bypassing whenever any target host presents an anti-bot challenge (`BlockedByAntiBotError`).

## Revisit Trigger

If `rbidocs.rbi.org.in` removes automated CAPTCHA gates or provides an authenticated bulk open-data feed, switch Master Direction ingestion back to canonical binary PDFs first while keeping HTML extraction as fallback.
