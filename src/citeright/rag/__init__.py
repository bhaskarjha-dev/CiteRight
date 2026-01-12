"""RAG pipeline orchestration, citation validation, and refusal handling."""

from citeright.rag.service import CiteRightService
from citeright.rag.validator import (
    LEGAL_DISCLAIMER,
    CitationSpan,
    DraftCitation,
    RefusalCode,
    ValidatedAnswer,
    validate_answer_citations,
)

__all__ = [
    "CiteRightService",
    "CitationSpan",
    "DraftCitation",
    "LEGAL_DISCLAIMER",
    "RefusalCode",
    "ValidatedAnswer",
    "validate_answer_citations",
]
