# ADR-0003: Two-Table Supersession Graph and Fail-Closed PostgreSQL FORCE RLS

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Financial regulations are amended in place under unchanged master-direction references, partially modified by subsequent notifications, or repealed outright. Simultaneously, private firm compliance records coexist with public regulatory clauses inside one database. Post-filtering permissions or timestamps in Python invites cross-tenant leaks and temporal hallucinations.

## Decision

1. **Two-Table Supersession Graph:**
   - `documents_lineage` stores directed edges (`amends`, `supersedes`, `repeals`, `effective_from`, `affected_clauses[]`).
   - `clause_versions` stores point-in-time clause rows with a generated `in_force DATERANGE` (`[effective_from, superseded_on)`) protected by a GiST exclusion constraint (`EXCLUDE USING gist (clause_id WITH =, in_force WITH &&)`), ensuring at most one active version of any clause on any `as_of` date.
2. **Fail-Closed `FORCE ROW LEVEL SECURITY`:**
   - Runtime queries connect as non-superuser `citeright_app` (`NOBYPASSRLS`) and execute inside a `READ ONLY` transaction after `SELECT set_config('app.tenant_id', ..., true)` and `SELECT set_config('app.acl_groups', ..., true)`.
   - `citeright.is_row_visible()` evaluates to `FALSE` whenever `app.tenant_id` is unset or empty.
   - `get_passage` returns identical `not_found` responses for nonexistent and unauthorized IDs to eliminate existence oracles.

## Revisit Trigger

Revisit if multi-hop conditional repeals require transitive recursive CTE traversal beyond materialized `superseded_on` intervals.
