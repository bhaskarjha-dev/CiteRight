# CiteRight 3-Minute Replay Demo Script

Generated deterministically offline via `make demo` and `uv run python scripts/record_replay.py`, producing both [demo-replay.json](demo-replay.json) and the standalone interactive browser viewer [replay.html](replay.html) plus sanitized telemetry spans in [sample_trace.json](traces/sample_trace.json).

## Walkthrough Sequence

1. **Historical Date (`asOf = 2024-06-01`, 0:00 to 0:45):** Query `POST /v1/answer` for Clause 18.b V-CIP retention. Retrieval filters `clause_versions.in_force @> '2024-06-01'::date` and returns `rbi-md-dor-kyc-2023-05-04#18.b` (five-year retention).
2. **Consolidated Date (`asOf = 2026-06-01`, 0:45 to 1:25):** Query the identical question with `as_of = 2026-06-01`. The two-table supersession graph (`documents_lineage` + `clause_versions`) returns `rbi-md-dor-kyc-2025-11-28#18.b` (eight-year encrypted archival).
3. **Regulator Compliance Gate (1:25 to 2:00):** Query SEBI LODR Regulation 30 timelines. Because SEBI records are indexed with `redistribution = permission-required` and `link_only = true`, the validator redacts verbatim quote text and returns the canonical SEBI URL alongside `"not legal advice, verify at source"`.
4. **Five-Firm `FORCE RLS` & Exact-Match Cache Isolation (2:00 to 2:35):** Prime `exact_cache` as `tenant_a` (`tenant_a:risk`), then replay identical restricted canary queries as `tenant_b` and as `tenant_a:compliance` without the `risk` group; both cache and retrieval miss cleanly with zero leaks.
5. **Stateless OAuth 2.1 `/mcp` (2026-07-28, 2:35 to 3:00):** Call `get_passage` on `tenant_a`'s restricted clause as `tenant_b`; the MCP server verifies `aud`/`iss` and returns the exact `not_found` payload used for nonexistent IDs.
