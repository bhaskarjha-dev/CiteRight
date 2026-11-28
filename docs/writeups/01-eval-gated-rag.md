# Eval-Gated RAG: What Moved Recall, Faithfulness, and Unit Cost

*Engineering note accompanying CiteRight.*

## Problem Framing

General-purpose document search frequently breaks on financial compliance queries for three predictable reasons:

1. **Identifier Specificity:** Queries citing exact regulatory circular numbers (`DOR.RRC.REC.302/33-01-010/2025-26`, `RBI/2025-26/100`) or paragraph paths (`clause 18.b`) often lose to semantically similar generic paragraphs under pure dense cosine similarity.
2. **Temporal Supersession (`asOf`):** Consolidated Master Directions amend earlier rules over time. Answering a question evaluated as of `2024-06-01` using a `2025-11-28` consolidated rule produces a plausible citation that is factually wrong for the audit date.
3. **Authorization Boundaries:** Enterprise compliance assistants hold both public regulations and private firm policies or board-restricted memos. Application-layer post-filtering leaves subtle leakage paths open through caches, rerankers, or differential `404` vs `403` error signals.

## Architectural Levers

1. **Two-Table Temporal Graph:** Separating document-level lineage (`documents_lineage`: `amends`, `supersedes`, `repeals`) from immutable clause intervals (`clause_versions` with `in_force daterange` enforced via PostgreSQL GiST exclusion constraints) lets point-in-time queries filter cleanly via `cv.in_force @> $as_of::date`.
2. **Single-SQL RRF Inside `FORCE RLS`:** Running lexical ranking (`ts_rank_cd` behind the `lexical(q, k)` interface), `halfvec(768)` HNSW dense search, and regex-extracted `idref` matching inside a `READ ONLY` PostgreSQL transaction guarantees every candidate passed to the reranker has already cleared `FORCE ROW LEVEL SECURITY` keyed to transaction-local caller claims.
3. **Identifier Guard and Verbatim Quote Validation:** Combining `#clause_suffix` scoring bonuses in reranking with deterministic verbatim-span verification and unmatched-identifier refusal prevents speculative answers when a caller asks about nonexistent circulars (`RBI/2099-00/999`) or unauthorized tenant canaries.
4. **Exact-Match RLS Cache and Token Metering:** Keying cached answers on `(tenant_id, acl_groups_hash, snapshot_tag, as_of_key, prompt_version, normalized_query_sha256, model_alias)` avoids shared semantic-cache bleed while metering every model call from `configs/prices.yaml`.

## Empirical Observations

All figures below trace directly to JSON outputs under `results/` and `evidence.json`:

- **Permission Isolation (`measured`):** Across `1,050` adversarial probes spanning `/v1/search`, `/v1/answer`, stateless `/mcp`, and primed `exact_cache` entries (`make eval SUITE=probes`), CiteRight recorded `0 / 1,050` cross-tenant leaks (`95%` Wilson CI `[0.0000, 0.0036]`).
- **Golden Test Suite (`pending_live_run` in offline stub mode):** On the frozen `200`-question `test` split (`66` standard, `64` unanswerable, `50` `asOf`, `40` Hindi, `40` abroad, `40` synthetic tenant across dev+test), offline end-to-end validation reached `Recall@5 = 1.0` and `Faithfulness = 1.0`. In the paired 7-arm ablation ladder (`n=157`), dropping temporal `asOf` and identifier tightening in `long_context_baseline` lowered `Recall@5` to `0.8662` (`[0.8153, 0.9172]`, paired delta `-0.1338`), isolating the cost of naive full-corpus dense retrieval.
- **Public `IndiaFinBench` Benchmark (`CC-BY-4.0`, `n=324` `test` split, `retrieval_smoke`):** On the 324 real RBI/SEBI benchmark items in `Rajveer-code/IndiaFinBench`, CiteRight's hybrid RRF + rerank retrieval achieved `Recall@5 = 0.8704` (`95%` CI `[0.8333, 0.9074]`), outperforming `long_context_baseline_recall_at_5 = 0.7809` (`[0.7346, 0.8241]`) by `+0.0895`.
- **Unit Economics (`measured`):** List-price modeling (`2026-11-28`, `1 USD = 85.00 INR`) places default `gemini-3.5-flash-lite` at `0.0642 INR/answer` (`$0.000755`), well inside the `0.50 INR` per-answer ceiling; upgrading to `gemini-4-hydrogen` costs `0.2359 INR/answer`.

## Open Live Execution Boundaries

- Generative LLM answer and judge runs require live provider credentials (`MODE=live`).
- Live RBI PDF binary downloads from `rbidocs.rbi.org.in` currently present an external anti-bot CAPTCHA page; automated fetching stops cleanly without bypassing, leaving live Docling annexure table verification (`docs/table-audit.md`) at `0 / 0` (`scope_limited`) until public PDFs are supplied locally in `data/raw/`.
- Cloud Run latency (`scope_limited` offline ASGI `p95 = 0.0036s`) and `<= 15%` billing delta reconciliation require a provisioned personal GCP target, and compliance second-rater agreement stays `withheld_layer2` until completed independently.
