# ADR-0002: Lexical Search Backend Parity (`ts_rank_cd` vs `pg_textsearch` BM25)

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Regulatory queries rely heavily on exact terms, thresholds, and circular identifiers alongside semantic similarity. PostgreSQL deployments vary in extension availability: Cloud SQL and self-hosted PostgreSQL can support specialized BM25 extensions (`pg_textsearch`), while managed AWS RDS PostgreSQL 17+ ships native full-text search (`tsvector` + `GIN` + `ts_rank_cd`) without third-party BM25 extensions.

## Decision

Keep both SQL queries behind the exact same `lexical(q, k)` CTE interface in `src/citeright/db/queries/`:
- **Default (`ts_rank_cd`):** `hybrid_rrf_rls.sql` using stored `GENERATED ALWAYS AS (to_tsvector('simple', ...))` with a `GIN` index and `ts_rank_cd(..., 32)` (never mislabeled as BM25). Works identically across local Docker, Windows/Linux PostgreSQL 17+/18, Cloud SQL, and AWS RDS.
- **Challenger (`pg_textsearch`):** `lexical_pg_textsearch.sql` using `<@> to_bm25query(...)`, selectable via `CITERIGHT_LEXICAL_BACKEND=pg_textsearch` and measured explicitly as its own arm in `docs/ablation-log.md`.

## Revisit Trigger

Promote `pg_textsearch` to default only if both Cloud SQL and AWS RDS parity targets ship the extension natively and ablation deltas exceed noise on the sealed test set.
