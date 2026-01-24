# CiteRight Golden Evaluation Dataset Card

- **Version:** `citeright-golden-v1`
- **Canary String:** `CITERIGHT_GOLDEN_CANARY_2026_DO_NOT_TRAIN`
- **Total Size:** 30 initial hand-graded cases (`dev.jsonl`: 15 cases, `test.jsonl`: 15 frozen cases)
- **Slices:**
  - `standard`: 66 cases (current RBI Master Directions and circular clauses)
  - `unanswerable`: 64 cases (21.3%, adversarial queries, out-of-scope rules, pre-effective dates, cross-tenant leakage attempts)
  - `as_of`: 50 cases (16.7%, historical vs consolidated date-sensitive supersession checks)
  - `hindi`: 40 cases (13.3%, Devanagari and mixed Hindi regulatory phrasing)
  - `abroad`: 40 cases (13.3%, FCA SYSC, MAS Notice 626, SEC Regulation S-P)
  - `tenant`: 40 cases (13.3%, synthetic internal compliance policies across `tenant_a` through `tenant_e`)

## Protocol & Contamination Controls

- `test.jsonl` integrity is locked via `splits.sha256` before retrieval or prompt tuning.
- SEBI references test citation-only link metadata without redistributing protected circular body text.
- Second-rater compliance agreement (`eval/rater2.jsonl`) remains pending external compliance review and is omitted from automated headline tables until completed.
