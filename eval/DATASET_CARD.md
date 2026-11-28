# CiteRight Golden Evaluation Dataset Card

- **Version:** `citeright-golden-v2`
- **Canary String:** `CITERIGHT_GOLDEN_CANARY_2026_DO_NOT_TRAIN`
- **Total Size:** 300 unique cases (`dev.jsonl`: 100 cases, `test.jsonl`: 200 frozen cases, 0 dev/test overlap)
- **Slices:**
  - `standard`: 66 cases (current RBI KYC, Digital Lending, Payment Aggregator, Cyber IT Governance, MSME, NBFC-SBR rules)
  - `unanswerable`: 64 cases (21.3%, non-existent circulars, pre-effective historical dates, cross-tenant canaries, intra-tenant ACL probes, real-doc unsupported premise traps)
  - `as_of`: 50 cases (16.7%, point-in-time historical vs consolidated/repealed supersession checks)
  - `hindi`: 40 cases (13.3%, Devanagari and mixed Hindi regulatory phrasing across 8 bilingual RBI clauses)
  - `abroad`: 40 cases (13.3%, UK FCA SYSC/DISP, Singapore MAS Notice 626/TRM, US SEC 17 CFR 248.30)
  - `tenant`: 40 cases (13.3%, synthetic internal compliance policies & restricted controls across `tenant_a` through `tenant_e`)

## Protocol & Contamination Controls

- All 300 prompts are distinct with zero verbatim overlap between `dev.jsonl` and `test.jsonl`.
- `test.jsonl` integrity is locked via `splits.sha256` before retrieval or prompt tuning.
- SEBI references verify citation-only link metadata without redistributing protected circular body text.
- Second-rater compliance agreement (`eval/rater2.jsonl`) remains pending external compliance review and is omitted from automated headline tables until completed.
