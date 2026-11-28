# CiteRight Architecture

CiteRight is a temporal and permission-aware retrieval-augmented generation (RAG) service and stateless MCP resource server over Indian financial regulation (RBI Master Directions, SEBI circulars, bilingual Hindi circulars, international reference slices, and five synthetic regulated firm workspaces).

## System Overview

1. **Offline Corpus Ingestion (`src/citeright/ingest/`)**
   - `fetcher.py`: Polite `1 req/s` HTTP client honoring RBI reuse notices and SEBI citation-only link mode, detecting anti-bot CAPTCHA HTML gates (`BlockedByAntiBotError`) and validating `%PDF-` magic headers before writing cached binaries.
   - `parser.py`: Docling PDF parser isolated to ingestion, extracting hierarchical section headings, printed paragraph paths (`#38.a.ii`), page/character offsets, and structural annexure table audits (`docs/table-audit.md`).
   - `supersession.py`: Extracts temporal lineage (`amends`, `supersedes`, `repeals`, `effective_from`) into a two-table supersession graph (`documents_lineage` paired with `clause_versions.in_force daterange` GiST exclusion intervals).
   - `tenants.py`: Deterministic generator producing five fictional regulated firms (`tenant_a` through `tenant_e`) with internal compliance policies, control catalogues, role directories, intra-tenant restricted ACL groups, and canary identifiers.

2. **Single-Store PostgreSQL 17+ / 18 Retrieval and Isolation (`src/citeright/db/`)**
   - Stores regulatory documents, temporal supersession lineage, `halfvec(768)` HNSW vectors (`pgvector >= 0.8.7` with `hnsw.iterative_scan = 'relaxed_order'`), generated `tsvector` indexes (`ts_rank_cd` behind a `lexical(q, k)` seam compared against `pg_textsearch` BM25), synthetic tenant tables, and exact-match `exact_cache`.
   - `FORCE ROW LEVEL SECURITY` on every table enforces `citeright.is_row_visible(tenant_id, acl)` keyed strictly to transaction-local `set_config('app.tenant_id', ...)` and `set_config('app.acl_groups', ...)`, running as non-superuser role `citeright_app` (`NOBYPASSRLS`).
   - `src/citeright/db/queries/hybrid_rrf_rls.sql` performs three-leg Reciprocal Rank Fusion (`k = 60` over lexical, dense vector, and regex-extracted `idref` legs) inside a single `READ ONLY` transaction before returning rows to the cross-encoder reranker (`src/citeright/rerank.py`).

3. **Custom Multi-Provider SDK Router and Telemetry (`src/citeright/llm.py`, `telemetry.py`)**
   - Direct client integration over official `google-genai`, `anthropic`, and `openai` SDKs mapped via logical aliases (`configs/models.yaml`) and metered from dated list prices (`configs/prices.yaml`), alongside zero-key local quantized ONNX (`multilingual-e5-base-onnx`, `bge-reranker-base-onnx`) and OpenAI-compatible local GPU inference (`local-gpu` alias via `llama-server`). Zero external proxy router is used.
   - Single pinned OpenTelemetry GenAI semantic conventions adapter (`src/citeright/telemetry.py`) emitting OTLP/HTTP spans carrying `gen_ai.provider.name`, token counts, INR cost, tenant, and W3C baggage `app.eval.case_id` while omitting raw prompt/response bodies by default (`CITERIGHT_TRACE_LOG_CONTENT=false`).

4. **Service Surfaces and OAuth 2.1 Resource Server (`src/citeright/api/`, `auth/`, `mcp/`)**
   - FastAPI OpenAPI 3.1 service exposing `POST /v1/search`, `POST /v1/answer` (JSON and native SSE streaming with client-disconnect task cancellation), `GET /v1/changes`, `/healthz`, `/readyz`, and RFC 9728 metadata at `/.well-known/oauth-protected-resource`.
   - Stateless Streamable HTTP MCP server at `/mcp` (`mcp >= 2.3.0`, 2026-07-28 revision, JSON responses enabled, session IDs and DCR disabled) exposing strictly two tools (`search_circulars`, `get_passage`), returning identical `not_found` payloads for missing and unauthorized passages.

## Request Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Caller as Caller / MCP Client
    participant Auth as OAuth 2.1 / IAP Verifier
    participant PG as PostgreSQL (FORCE RLS)
    participant Rerank as Reranker (Authorized Rows)
    participant Router as Custom SDK Router (llm.py)
    participant Val as Provenance & SEBI Validator

    Caller->>Auth: Bearer JWT / IAP / ALB Assertion + Request (asOf)
    Auth-->>Auth: Verify JWKS, iss (RFC 9207), aud (RFC 8707) -> Principal
    Auth->>PG: BEGIN READ ONLY + set_config(tenant_id, acl_groups, true)
    PG-->>PG: Check exact_cache (RLS + query_sha256 + as_of + alias)
    PG->>Rerank: Top-K three-leg RRF candidates in force at asOf
    Rerank->>Router: Generate structured answer & draft citations
    Router->>Val: JSON schema validated response + token/INR usage
    Val-->>Val: Verify verbatim quotes, char offsets, and SEBI link-only gate
    Val-->>Caller: Cited Answer + "not legal advice, verify at source"
```

## Exact-Match Caching Boundary

`exact_cache` keys responses by `(tenant_id, acl_groups_hash, snapshot_tag, as_of_key, prompt_version, normalized_query_sha256, model_alias)` under `FORCE ROW LEVEL SECURITY`. Shared semantic vector caches are excluded by design because fuzzy cosine reuse across phrasing variations risks both stale temporal answers (`asOf` date mismatch) and subtle cross-tenant or intra-tenant ACL bleed.

## Deployment Topology

- Multi-stage non-root container (`Dockerfile`) listening on `$PORT` with zero ingestion-heavy dependencies in the serving image.
- OpenTofu-tested Terraform configuration (`infra/gcp/`) provisions Cloud SQL PostgreSQL 17, Cloud Run v2 with `iap_enabled = true` and `min_instance_count = 0`, Secret Manager secrets, and a migration job, wrapped by `scripts/cloud_bench.sh` with automatic teardown on exit.
