# Security Model

## Identity and Access Control

- **OAuth 2.1 Resource Server (`src/citeright/auth/oauth.py`):** Validates bearer JWT signatures against configured JWKS (`RS256` / `ES256`), strictly checking `iss` (RFC 9207) and `aud` (RFC 8707) on both HTTP `/v1/*` routes and stateless `/mcp` (2026-07-28). Exposes RFC 9728 Protected Resource Metadata at `/.well-known/oauth-protected-resource`.
- **Platform Assertions:** Supports GCP Cloud Run IAP (`X-Goog-IAP-JWT-Assertion`) and AWS ALB (`X-Amzn-Oidc-Data`, `ES256`, verified `signer` ARN).
- **Zero Token Passthrough:** Upstream tokens are verified and mapped to `Principal(sub, iss, aud, tenant_id, acl_groups)` locally; caller identity is never accepted from HTTP request bodies.

## PostgreSQL `FORCE ROW LEVEL SECURITY`

- Runtime connections authenticate as non-superuser role `citeright_app` (`NOBYPASSRLS`).
- Every retrieval, passage lookup, lineage query, and cache operation sets transaction-local settings inside `BEGIN`:
  `SELECT set_config('app.tenant_id', ..., true); SELECT set_config('app.acl_groups', ..., true);`
- `citeright.is_row_visible()` fails closed whenever `app.tenant_id` is unset or empty.
- `get_passage` returns identical `not_found` responses for nonexistent and unauthorized passages so the server never acts as an existence oracle.

## Cache and Supply-Chain Boundaries

- **Exact-Match RLS Cache Only:** `exact_cache` stores payloads keyed by `(tenant_id, acl_groups_hash, snapshot_tag, as_of_key, prompt_version, normalized_query_sha256, model_alias)` under `FORCE RLS`. No shared semantic vector cache is used.
- **Official SDKs Only:** `src/citeright/llm.py` uses official `google-genai`, `anthropic`, and `openai` client libraries directly without external proxy wrappers.
- **Telemetry Sanitization:** `src/citeright/telemetry.py` omits prompt and completion bodies from exported spans by default (`CITERIGHT_TRACE_LOG_CONTENT=false`).
