# Engineering Process

CiteRight follows specification-first, contract-verified, and evaluation-gated engineering practice across five progressive stages.

## Development Workflow

1. **Written Contracts and Decision Records First:**
   - External interfaces live as machine-validated schemas and specifications before service wiring: `contracts/c1/manifest.schema.json` (corpus snapshot format), `contracts/c3/openapi.json` (HTTP retrieval/answer API), and `contracts/c8/evidence.schema.json` (automated evidence output).
   - Key technical trade-offs (model selection, `ts_rank_cd` vs `pg_textsearch` lexical search, two-table supersession with `FORCE RLS`, custom SDK router vs proxy dependencies, exact-match caching, and non-CAPTCHA HTML/PDF ingestion) are documented alongside explicit revisit triggers in `docs/adr/0001` through `0005`.

2. **Hand-Authored Security and Retrieval Core:**
   - The core three-leg Reciprocal Rank Fusion (`k = 60`) and PostgreSQL `FORCE ROW LEVEL SECURITY` query (`src/citeright/db/queries/hybrid_rrf_rls.sql`) and SQL migrations (`src/citeright/db/migrations/001` through `003`) are maintained cleanly in readable SQL with parameterized bindings so security reviewers can audit query isolation boundaries without framework indirection.
   - Database isolation assumptions are guarded both in local unit checks (verifying exact `SET TRANSACTION READ ONLY` and `set_config` sequencing) and against live PostgreSQL `pgvector` in CI (`tests/db/test_postgres_rls.py`).

3. **Frozen Holdout Splits and Automated Gate Enforcement:**
   - Evaluation splits (`eval/golden/dev.jsonl` and `eval/golden/test.jsonl`) are checksum-pinned in `eval/golden/splits.sha256` before retrieval tuning.
   - `holdout.toml` binds thresholds across every PR and release (`recall_at_5_min = 0.85`, `faithfulness_min = 0.90`, `p95_latency_seconds_max = 2.5`, `mean_cost_inr_max = 0.50`, `cross_tenant_leaks_max = 0`, `probe_count_min = 1000`, required ablation arms including negative controls, and cloud billing reconciliation tolerance `<= 15.0%`).
   - `python -m citeright.cli gate` verifies SHA-256 split integrity, slice ratios, probe outcomes, cost, latency, and `evidence.json` schema conformance automatically.

4. **Honest Metrics and Scope Separation:**
   - Headline figures in `README.md`, `evidence.json`, `docs/ablation-log.md`, and `docs/tradeoffs.md` are regenerated programmatically by `make evidence` directly from timestamped JSON files under `results/`.
   - Offline smoke checks (`pending_live_run`), local ASGI benchmarks or externally gated fetches (`scope_limited`), and unexecuted human compliance second-rater labels (`withheld_layer2`) remain explicitly tagged by status until their real executions occur.
   - All temporary and binary caches stay excluded from version control via `.gitignore` and verified by `scripts/check_hygiene.py`.
