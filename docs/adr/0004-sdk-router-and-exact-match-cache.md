# ADR-0004: Custom Official-SDK Router and Exact-Match RLS Cache

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Third-party unified model proxy packages add supply-chain exposure and obscure per-request token/cache accounting, while shared semantic vector caches risk cross-tenant leakage or false-positive regulatory hits on subtle date/entity differences.

## Decision

1. **Thin Custom SDK Router (`src/citeright/llm.py`):** Wrap official `google-genai`, `anthropic`, and `openai` Python SDKs directly with token-bucket rate limiting, retries, fallback chains (`configs/models.yaml`), Pydantic JSON Schema structured outputs, and exact USD/INR cost calculation (`configs/prices.yaml`).
2. **Exact-Match PG RLS + Prompt Cache Only:** Cache full answer payloads solely in PostgreSQL `exact_cache` under `FORCE RLS`, keyed on `(tenant_id, acl_groups_hash, snapshot_tag, as_of_key, prompt_version, normalized_query_sha256, model_alias)`. Combine with stable prompt prefixes for provider-side implicit/explicit prompt caching. Never deploy a shared semantic vector cache.

## Revisit Trigger

Revisit if a new official provider SDK requires an adapter update or if regulatory workloads require dedicated self-hosted OpenAI-compatible inference endpoints.
