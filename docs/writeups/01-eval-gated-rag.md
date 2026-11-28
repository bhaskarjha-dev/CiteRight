# Eval-Gated RAG: What Moved Recall, Faithfulness, and Unit Cost

*Engineering note accompanying CiteRight.*

## Problem Framing

General-purpose document search frequently breaks on financial compliance queries for three predictable reasons:

1. **Identifier Specificity:** Queries citing exact regulatory circular numbers (`DOR.RRC.REC.302/33-01-010/2025-26`, `RBI/2025-26/100`) or paragraph paths (`clause 18.b`, `FCA SYSC 4.1.1R`) often lose to semantically similar generic paragraphs under unweighted lexical or naive dense search.
2. **Temporal Supersession (`asOf`):** Consolidated Master Directions amend or repeal earlier rules over time. Answering a question evaluated as of `2024-06-01` using a `2025-11-28` consolidated rule produces a plausible citation that is factually wrong for the audit date.
3. **Authorization Boundaries:** Enterprise compliance assistants hold both public regulations and private firm policies or board-restricted memos. Application-layer post-filtering leaves subtle leakage paths open through caches, rerankers, or differential `404` vs `403` error signals.

## Architectural Levers

1. **Two-Table Temporal Graph:** Separating document-level lineage (`documents_lineage`: `amends`, `supersedes`, `repeals`) from immutable clause intervals (`clause_versions` with `in_force daterange` enforced via PostgreSQL GiST exclusion constraints) lets point-in-time queries filter cleanly via `cv.in_force @> $as_of::date`.
2. **Single-SQL RRF Inside `FORCE RLS`:** Running lexical ranking (`ts_rank_cd` behind the `lexical(q, k)` interface compared against BM25 `pg_textsearch` scoring), `halfvec(768)` HNSW dense search (`multilingual-e5-base-onnx` or `gemini-embedding-2`), and regex-extracted `idref` matching inside a `READ ONLY` PostgreSQL transaction guarantees every candidate passed to the reranker has already cleared `FORCE ROW LEVEL SECURITY` keyed to transaction-local caller claims.
3. **Identifier Guard, Cross-Encoder Reranking, and Verbatim Quote Validation:** Combining `#clause_suffix` scoring with contextual `bge-reranker-base-onnx` cross-encoder reranking, deterministic verbatim-span verification, and unmatched-identifier refusal prevents speculative answers when a caller asks about nonexistent circulars (`RBI/2099-00/999`) or unauthorized tenant canaries.
4. **Exact-Match RLS Cache and Token Metering:** Keying cached answers on `(tenant_id, acl_groups_hash, snapshot_tag, as_of_key, prompt_version, normalized_query_sha256, model_alias)` avoids shared semantic-cache bleed while metering every model call from `configs/prices.yaml`.

## Empirical Observations

All figures below trace directly to JSON outputs under `results/`, `docs/table-audit.md`, and `evidence.json`:

- **Permission Isolation (`measured`, `local_gpu`):** Across `1,050` adversarial probes spanning `/v1/search`, `/v1/answer`, stateless `/mcp`, and primed `exact_cache` entries (`make eval SUITE=probes MODE=local_gpu`), CiteRight recorded `0 / 1,050` cross-tenant leaks (`95%` Wilson CI `[0.0000, 0.0036]`).
- **7-Arm Neural Retrieval Ablation on `corpus-2026-11-28` (`measured`):** Across all `n=157` answerable cases in `citeright-golden-v2` `test.jsonl` over `1,257` real and synthetic clauses (`multilingual-e5-base-onnx` + `bge-reranker-base-onnx`), unweighted `lexical_ts_rank_cd` scored `Recall@5 = 0.4777` (`[0.4013, 0.5541]`, delta `-0.5096` vs `hybrid_rrf`) due to stopword/table-length noise, whereas BM25 (`lexical_pg_textsearch`) jumped to `0.9936`. Full `hybrid_rerank_contextual` reached `0.9936` (`[0.9809, 1.0000]`, delta `+0.0064`), while omitting `asOf`, `idref`, and entity scoping in `long_context_baseline` degraded `Recall@5` to `0.9299` (`[0.8854, 0.9682]`, delta `-0.0573`).
- **Golden End-to-End Local GPU Suite (`measured`, `n=200`):** On the frozen `200`-question `test` split (`66` standard, `64` unanswerable, `50` `asOf`, `40` Hindi, `40` abroad, `40` synthetic tenant across dev+test, zero cross-split question overlap) evaluated via `Qwen3-4B-Q4_K_M` (`qwen3-4b-local` on RTX 3500 Ada 12 GB, `multilingual-e5-base-onnx`, and `bge-reranker-base-onnx`), CiteRight achieved `Recall@5 = 0.985` (`[0.9650, 1.0000]`), `MRR@10 = 0.9756` (`[0.9542, 0.9925]`), `Faithfulness = 0.965` (`[0.9350, 0.9851]`), and `Answer Correctness = 0.905` (`[0.8650, 0.9450]`), with every slice clearing `>= 0.925` faithfulness (`standard 0.9318`, `unanswerable 0.9535`, `as_of 1.0000`, `hindi 1.0000`, `abroad 0.9259`, `tenant 1.0000`) and `>= 0.95` Recall@5. Live hosted cloud runs (`--mode live`) enable external judge/model parity comparisons.
- **Docling Table Extraction Audit (`measured`):** Across official RBI HTML Master Directions, RBI Hindi `Utkarsh` PDF, and US SEC Regulation S-P Final Rule PDF, Docling structural verification cleared `80 / 83` audited annexure tables (`>= 30` gate met; see `docs/table-audit.md`).
- **Public `IndiaFinBench` Benchmark (`CC-BY-4.0`, `n=324` `test` split, `measured`, `local_gpu`):** On the 324 real RBI/SEBI benchmark items in `Rajveer-code/IndiaFinBench`, full hybrid RRF + contextual rerank + `qwen3-4b-local` evaluation achieved `Recall@5 = 0.9784` (`95%` CI `[0.9630, 0.9938]`) and `Accuracy = 0.8827` (`[0.8457, 0.9167]`).
- **Unit Economics (`measured`):** List-price modeling (`2026-11-28`, `1 USD = 85.00 INR`) places default `gemini-3.5-flash-lite` at `0.0642 INR/answer` (`$0.000755`) and quantized `qwen3-4b-local` GPU inference at `0.0063 INR/answer` (`$0.000075`), both well under the `0.50 INR` per-answer ceiling.

## Open Live Execution Boundaries

- Live hosted generative LLM/judge parity runs (`--mode live`) require provider credentials (`GEMINI_API_KEY`).
- Binary PDF links hosted on `rbidocs.rbi.org.in` sit behind an interactive audio CAPTCHA gate; automated fetching stops cleanly without bypassing, while non-CAPTCHA RBI HTML Master Directions and public Hindi/SEC PDFs supply the `80 / 83` audited tables.
- Cloud Run p95 latency (`scope_limited` offline ASGI `p95 = 0.0023s`) and `<= 15%` billing delta reconciliation require a provisioned GCP project, and compliance second-rater agreement stays `withheld_layer2` until completed independently.
