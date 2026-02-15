# Security Model

## Identity and Access Control

- Gateway identity headers resolve callers to `Principal(sub, iss, aud, tenant_id, acl_groups)` server-side; caller identity is never read from query/answer request bodies.

## PostgreSQL `FORCE ROW LEVEL SECURITY`

- Runtime connections authenticate as non-superuser role `citeright_app` (`NOBYPASSRLS`).
- Every retrieval, passage lookup, and cache operation sets transaction-local settings inside `BEGIN`:
  `SELECT set_config('app.tenant_id', ..., true); SELECT set_config('app.acl_groups', ..., true);`
- `citeright.is_row_visible()` fails closed whenever `app.tenant_id` is unset or empty.
