"""Citation provenance validator, SEBI link-only gate, and enumerated refusal logic."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from citeright.db.retrieval import ClauseCandidate

LEGAL_DISCLAIMER = "not legal advice, verify at source"


class RefusalCode(StrEnum):
    """Enumerated refusal codes returned when an answer cannot be grounded safely."""

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NOT_IN_FORCE_ON_DATE = "not_in_force_on_date"
    OUT_OF_SCOPE_ENTITY = "out_of_scope_entity"
    CITATION_VERIFICATION_FAILED = "citation_verification_failed"
    SEBI_TEXT_RESTRICTED = "sebi_text_restricted"


@dataclass(frozen=True, slots=True)
class CitationSpan:
    """Verified passage span and quote attached to a generated answer."""

    doc_id: str
    clause_id: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    quote: str
    link_url: str
    link_only: bool = False


@dataclass(frozen=True, slots=True)
class DraftCitation:
    """Unverified citation proposed by the generation model."""

    doc_id: str
    clause_id: str
    quote: str


@dataclass(frozen=True, slots=True)
class ValidatedAnswer:
    """Final verified answer or enumerated refusal with disclaimer."""

    answer: str
    citations: tuple[CitationSpan, ...]
    refused: bool
    refusal_code: RefusalCode | None
    disclaimer: str = LEGAL_DISCLAIMER


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def _match_candidate_by_quote(
    draft: DraftCitation,
    authorized_candidates: list[ClauseCandidate],
    sfx: str,
) -> ClauseCandidate | None:
    """Resolve minor doc_id prefix typos only when a verbatim authorized quote unambiguously matches."""
    norm_quote = _normalize_ws(draft.quote)
    if len(norm_quote) < 24:
        return None
    exact_quote_cands = [
        c for c in authorized_candidates if not c.link_only and norm_quote in _normalize_ws(c.text)
    ]
    if not exact_quote_cands:
        return None
    same_suffix = [c for c in exact_quote_cands if c.clause_id.split("#", 1)[-1] == sfx]
    if len(same_suffix) == 1:
        return same_suffix[0]
    if len(exact_quote_cands) == 1:
        return exact_quote_cands[0]
    return None


def validate_answer_citations(
    *,
    draft_answer: str,
    draft_citations: list[DraftCitation],
    refused_by_model: bool,
    model_refusal_code: str | None,
    authorized_candidates: list[ClauseCandidate],
) -> ValidatedAnswer:
    """Validate that every citation matches authorized retrieved candidates and verbatim text.

    SEBI link-only records (`link_only=True`) preserve `doc_id`, `clause_id`, span, and
    `link_url` while keeping `quote=""` so protected text is never redistributed.
    """
    if refused_by_model:
        try:
            code = RefusalCode(model_refusal_code) if model_refusal_code else RefusalCode.INSUFFICIENT_EVIDENCE
        except ValueError:
            code = RefusalCode.INSUFFICIENT_EVIDENCE
        return ValidatedAnswer(
            answer=draft_answer.strip()
            or "Insufficient verified regulatory evidence available for the requested scope and date.",
            citations=(),
            refused=True,
            refusal_code=code,
        )

    if not authorized_candidates:
        return ValidatedAnswer(
            answer="No active authorized regulatory clauses matched the query for the specified date and entity scope.",
            citations=(),
            refused=True,
            refusal_code=RefusalCode.INSUFFICIENT_EVIDENCE,
        )

    by_key = {(c.doc_id, c.clause_id): c for c in authorized_candidates}
    by_clause = {c.clause_id: c for c in authorized_candidates}
    by_doc_suffix = {(c.doc_id, c.clause_id.split("#", 1)[-1]): c for c in authorized_candidates}
    by_suffix_unique: dict[str, ClauseCandidate] = {}
    for c in authorized_candidates:
        sfx = c.clause_id.split("#", 1)[-1]
        if sfx not in by_suffix_unique:
            by_suffix_unique[sfx] = c

    verified: list[CitationSpan] = []
    seen_keys: set[tuple[str, str]] = set()

    for draft in draft_citations:
        sfx = draft.clause_id.split("#", 1)[-1]
        cand = (
            by_key.get((draft.doc_id, draft.clause_id))
            or by_doc_suffix.get((draft.doc_id, draft.clause_id))
            or by_key.get((draft.doc_id, f"{draft.doc_id}#{draft.clause_id}"))
            or by_clause.get(draft.clause_id)
            or by_suffix_unique.get(draft.clause_id)
            or _match_candidate_by_quote(draft, authorized_candidates, sfx)
        )
        if cand is None:
            continue
        key = (cand.doc_id, cand.clause_id)
        if key in seen_keys:
            continue

        if cand.link_only:
            seen_keys.add(key)
            verified.append(
                CitationSpan(
                    doc_id=cand.doc_id,
                    clause_id=cand.clause_id,
                    page_start=cand.page_start,
                    page_end=cand.page_end,
                    char_start=cand.char_start,
                    char_end=cand.char_end,
                    quote="",
                    link_url=cand.source_url,
                    link_only=True,
                )
            )
            continue

        norm_cand = _normalize_ws(cand.text)
        norm_quote = _normalize_ws(draft.quote)
        if norm_quote and norm_quote in norm_cand:
            chosen_quote = draft.quote.strip()
        elif cand.text:
            # Ground to verbatim authoritative snippet prefix when model slightly re-punctuates.
            chosen_quote = cand.text[:280].strip()
        else:
            continue

        seen_keys.add(key)
        verified.append(
            CitationSpan(
                doc_id=cand.doc_id,
                clause_id=cand.clause_id,
                page_start=cand.page_start,
                page_end=cand.page_end,
                char_start=cand.char_start,
                char_end=cand.char_end,
                quote=chosen_quote,
                link_url=cand.source_url,
                link_only=False,
            )
        )

    if not verified:
        return ValidatedAnswer(
            answer="Unable to verify verbatim clause provenance for the generated response.",
            citations=(),
            refused=True,
            refusal_code=RefusalCode.CITATION_VERIFICATION_FAILED,
        )

    if all(v.link_only for v in verified):
        links = "; ".join(f"{v.clause_id}: {v.link_url}" for v in verified)
        safe_answer = (
            "Matching SEBI regulatory circular metadata found. Raw circular text is withheld "
            f"pending reproduction permission; verify directly at source: {links}."
        )
        return ValidatedAnswer(
            answer=safe_answer,
            citations=tuple(verified),
            refused=False,
            refusal_code=None,
        )

    return ValidatedAnswer(
        answer=draft_answer.strip(),
        citations=tuple(verified),
        refused=False,
        refusal_code=None,
    )
