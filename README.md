# CiteRight

Temporal and permission-aware retrieval-augmented generation (RAG) service and stateless MCP resource server for Indian financial regulation (RBI Master Directions and SEBI circulars). CiteRight answers questions **as of a historical date (`asOf`)** with paragraph-level provenance, or refuses with an enumerated reason code, within tested PostgreSQL Row-Level Security (`FORCE RLS`) boundaries.

## Evidence

<!-- EVIDENCE_TABLE_START -->
| Claim | Metric | Value [CI] | n | Status | Command | Results |
|---|---|---|---:|---|---|---|
| Cross-tenant isolation across API, stateless /mcp, and exact-match cache | `cross_tenant_leaks [95% Wilson CI]` | 0 / 1050 [0.0000, 0.0036] | 1050 | `measured` | `make eval SUITE=probes` | `results/probes/2026-11-28-6cb78cd/results.json` |
| Retrieval quality across standard, asOf, Hindi, abroad, and tenant slices | `recall@5 [95% CI]` | 0.985 [0.9650, 1.0000] | 200 | `measured` | `make eval SUITE=answer SPLIT=test MODE=local_gpu` | `results/answer/2026-11-28-6cb78cd/results.json` |
| Groundedness and citation fidelity on golden set | `faithfulness [95% CI]` | 0.965 [0.9350, 0.9851] | 200 | `measured` | `make eval SUITE=answer SPLIT=test MODE=local_gpu` | `results/answer/2026-11-28-6cb78cd/results.json` |
| Baseline ablation ladder including negative long-context comparison | `best_arm recall@5 [95% CI]` | lexical_pg_textsearch: 0.9936 [0.9809, 1.0000] | 157 | `measured` | `make eval SUITE=ablation SPLIT=test MODE=local_gpu` | `results/ablation/2026-11-28-6cb78cd/results.json` |
| IndiaFinBench public Indian financial regulation accuracy | `accuracy [95% CI]` | 0.8827 [0.8457, 0.9167] | 324 | `measured` | `make eval SUITE=indiafinbench SPLIT=test MODE=local_gpu` | `results/indiafinbench/2026-11-28-6cb78cd/results.json` |
| Docling PDF annexure table parsing structural audit | `verified_tables` | 80 / 83 | 83 | `measured` | `make data` | `docs/table-audit.md` |
| List-price cost per answer at default model alias | `mean INR / answer` | 0.0642 | 7 | `measured` | `make cost` | `results/cost/2026-11-28-6cb78cd/results.json` |
| Warm p95 latency across 1, 4, and 8 concurrent async callers | `p95 seconds` | 0.0024 | 52 | `scope_limited` | `make bench` | `results/bench/2026-11-28-2920db8/results.json` |
| Compliance second-rater inter-annotator agreement | `Cohen kappa [95% CI]` | - | 0 | `withheld_layer2` | `make test` | - |
<!-- EVIDENCE_TABLE_END -->

> **Non-claims & compliance notice:** CiteRight outputs are not legal advice; always verify citations at the official regulator source. Public RBI texts follow RBI reuse notices, and SEBI entries operate in citation-only link mode (metadata and canonical URLs without raw text redistribution) until written permission is granted. All five regulated firm tenants (`tenant_a` through `tenant_e`) are 100% synthetic fixtures.

## Architecture

```mermaid
flowchart LR
    subgraph BUILD["Offline Corpus Ingestion CLI"]
        SRC["RBI & SEBI Official Portals"] --> FETCH["Polite Fetcher (1 req/s, SHA-256)"]
        FETCH --> PARSE["Docling Parser + Table Audit + Supersession Graph"]
        TEN["5 Synthetic Firms (Policies, Controls, Canaries)"] --> PARSE
        PARSE --> EMB["Batch Embeddings (ONNX E5 / gemini-embedding-2, 768d)"]
    end

    subgraph PG["PostgreSQL 17+ / 18 (pgvector, FORCE RLS)"]
        CL[("documents_lineage & clause_versions")]
        CA[("exact_cache (FORCE RLS keyed)")]
    end

    EMB --> CL

    subgraph SVC["FastAPI Service + Stateless /mcp (OAuth 2.1 RS)"]
        AUTH["OAuth 2.1 JWT / IAP Verification (aud, iss)"]
        RET["SET LOCAL tenant + acl_groups + asOf -> Hybrid RRF"]
        RR["Cross-Encoder Reranker (authorized rows only)"]
        GEN["Custom SDK Router (llm.py) + Structured Output"]
        VAL["Verbatim Quote Validator + SEBI Link Gate + Refusal"]
    end

    CALL["HTTP JSON/SSE & Stateless /mcp (2026-07-28)"] --> AUTH --> RET --> RR --> GEN --> VAL --> CALL
    AUTH -.-> CA
    GEN -.-> OTEL["OpenTelemetry GenAI Adapter (OTLP/HTTP)"]
```

## Quickstart

```bash
make setup          # Create uv environment and install locked dependencies
make test           # Run fast offline unit, contract, API, and MCP tests
make demo           # Run offline end-to-end fixture demo (< 5 minutes)
make check          # Lint, strict pyrefly types, lock check, hygiene, and 1,000+ stub probes
uv run python scripts/setup_local_models.py --check   # Check local ONNX/GGUF & GPU readiness
```

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Engineering Process](docs/PROCESS.md)
- [Eval-Gated RAG Write-up](docs/writeups/01-eval-gated-rag.md)
- [Local GPU & ONNX Evaluation Guide](docs/LOCAL_GPU_SETUP.md)
- [Interactive Demo Replay Viewer](docs/replay.html) ([Walkthrough Script](docs/demo-replay.md))
- [Evaluation Dataset Card](eval/DATASET_CARD.md)
- [Decision Records](docs/adr/)
- [Ablation Log](docs/ablation-log.md)
- [Trade-offs](docs/tradeoffs.md)
- [Security Model](docs/SECURITY.md)
- [Annexure Table Audit](docs/table-audit.md)
