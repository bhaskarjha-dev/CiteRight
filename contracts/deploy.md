# C7 Deployment Environment Contract

Every OCI container deployment (local Compose, Cloud Run, ECS Fargate, or GKE) uses these environment variables. Secret values must be injected from the platform secret store and never baked into images or committed to git.

| Variable | Required | Default | Description |
|---|---|---|---|
| `PORT` | Yes (Cloud Run) | `8000` | HTTP listener port |
| `DATABASE_URL` | Yes | - | PostgreSQL 17+ connection URI (`postgresql://citeright_app:...@host:5432/citeright`) |
| `DATABASE_ADMIN_URL` | Migrate/Seed only | - | Privileged role URI used only by `citeright migrate` and `citeright seed` |
| `CITERIGHT_SNAPSHOT_TAG` | No | `corpus-fixture-v2` | Active C1 snapshot tag |
| `CITERIGHT_AUTH_MODE` | Yes | `oidc` | One of `oidc`, `iap`, `alb`, or `dev-insecure` (local demo/tests only) |
| `OAUTH_ISSUER` | If `oidc` | - | Expected OIDC token issuer (`iss`, RFC 9207) |
| `OAUTH_AUDIENCE` | If `oidc`/`iap` | - | Expected Resource Server audience (`aud`, RFC 8707) |
| `OAUTH_JWKS_URL` | If `oidc` | - | JWKS endpoint or local JSON keyset path |
| `OAUTH_PROTECTED_RESOURCE_URL` | No | `http://localhost:8000/mcp` | Canonical resource URI returned at `/.well-known/oauth-protected-resource` (RFC 9728) |
| `GEMINI_API_KEY` | Live LLM/Embed | - | Secret Manager ref `gemini-api-key` |
| `GROQ_API_KEY` | Optional fallback | - | Secret Manager ref `groq-api-key` |
| `MISTRAL_API_KEY` | Optional fallback | - | Secret Manager ref `mistral-api-key` |
| `CITERIGHT_LEXICAL_BACKEND` | No | `ts_rank_cd` | Lexical leg behind `lexical(q, k)`: `ts_rank_cd` or `pg_textsearch` |
| `CITERIGHT_RERANK_BACKEND` | No | `onnx` | Cross-encoder rerank backend (`onnx`, `lexical`, `none`) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | No | - | Optional OTLP/HTTP collector endpoint for C6 GenAI traces |
| `CITERIGHT_TRACE_LOG_CONTENT` | No | `false` | Keep `false` in production so prompt/response content stays out of spans |
