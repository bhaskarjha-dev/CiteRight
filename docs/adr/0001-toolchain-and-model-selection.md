# ADR-0001: Toolchain, SDK, and Initial MCP Transport

- **Status:** Accepted
- **Date:** 2025-11-08

## Context

CiteRight requires reproducible Python 3.13 tooling, official provider SDKs with structured outputs, 768-dimensional embeddings, and an MCP server exposing regulatory retrieval tools to agent clients.

## Decision

1. **Python & Packaging:** Python `3.13` managed by `uv` (`src/` layout), linted by `ruff`, and tested with `pytest` and `Hypothesis`.
2. **Model Access:** Use official `google-genai`, `anthropic`, and `openai` SDKs behind logical aliases in `configs/models.yaml` (`gemini-2.5-flash` default, `text-embedding-004` at 768 dims).
3. **MCP Surface (`2024-11-05` spec):** Expose `/sse` and `/messages` over HTTP+SSE transport with session IDs (`search_circulars`, `get_passage`).

## Revisit Trigger

Re-evaluate model pins and MCP transport specifications as upstream releases evolve.
