# ADR-0001: Toolchain, SDK, and Model Pinning

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

CiteRight requires current Python tooling, official model SDKs with structured output guarantees, multimodal-capable 768-dimensional embeddings, and standards-compliant MCP serving without third-party proxy layers or deprecated APIs.

## Decision

1. **Python & Packaging:** Python `3.13` / `3.14` managed by `uv` (`src/` layout, `uv.lock`), linted by `ruff`, type-checked by `pyrefly`, and property-tested with `pytest` and `Hypothesis`.
2. **Model Access (`src/citeright/llm.py`):** Use official SDKs (`google-genai >= 3.6.1`, `anthropic >= 2.14.0`, `openai >= 3.60.0`) behind logical aliases in `configs/models.yaml`.
   - Generation default (`chat-default`, `chat-cheap`): `gemini-3.5-flash-lite` (Interactions API) with `gemini-4-hydrogen` as judge/fallback (replacing deprecated `gemini-2.0-*` models).
   - Embeddings (`embed`): `gemini-embedding-2` configured at `output_dimensionality=768` (replacing legacy `text-embedding-004`).
3. **MCP Surface:** Mount stateless Streamable HTTP `/mcp` (`mcp >= 2.3.0`, 2026-07-28 revision) as an OAuth 2.1 Resource Server exposing `search_circulars` and `get_passage`.

## Revisit Trigger

Re-evaluate pins when upstream SDK major versions release or if free-tier rate limits shift cost/latency trade-offs in `configs/prices.yaml`.
