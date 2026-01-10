"""Cross-encoder reranking strictly over RLS-authorized retrieval candidates."""

from __future__ import annotations

import math
import re
import time
from dataclasses import replace
from typing import Any, Protocol

from citeright.db.retrieval import ClauseCandidate, extract_clause_suffixes


class Reranker(Protocol):
    """Protocol for scoring (query, passage) pairs on authorized rows only."""

    model_name: str

    async def rerank(
        self,
        query: str,
        candidates: list[ClauseCandidate],
        *,
        top_k: int = 5,
    ) -> list[ClauseCandidate]: ...


def _lexical_overlap_score(query: str, cand: ClauseCandidate) -> float:
    q_terms = {t for t in re.findall(r"[\w\u0900-\u097F]+", query.lower()) if len(t) > 1}
    if not q_terms:
        return cand.rrf_score
    doc_text = f"{cand.clause_id} {' '.join(cand.heading_path)} {cand.text}".lower()
    d_terms = set(re.findall(r"[\w\u0900-\u097F]+", doc_text))
    overlap = len(q_terms & d_terms) / max(1, len(q_terms))
    # Combine exact token coverage, identifier hit boost, clause suffix boost, and RRF prior.
    id_bonus = 0.20 if cand.id_rank is not None else 0.0
    clause_suffix = cand.clause_id.split("#", 1)[-1].lower()
    suffixes = extract_clause_suffixes(query)
    clause_bonus = 0.45 if any(clause_suffix == s or clause_suffix.startswith(f"{s}.") for s in suffixes) else 0.0
    return round(0.55 * overlap + 0.35 * min(1.0, cand.rrf_score * 20.0) + id_bonus + clause_bonus, 6)


class LexicalOverlapReranker:
    """Fast deterministic zero-network reranker used in offline tests and fallback paths."""

    model_name = "lexical-overlap-rerank-v1"

    async def rerank(
        self,
        query: str,
        candidates: list[ClauseCandidate],
        *,
        top_k: int = 5,
    ) -> list[ClauseCandidate]:
        scored = [replace(cand, rerank_score=_lexical_overlap_score(query, cand)) for cand in candidates]
        scored.sort(
            key=lambda c: (
                -(c.rerank_score or 0.0),
                -c.rrf_score,
                -c.effective_from.toordinal(),
                c.clause_id,
            )
        )
        return scored[:top_k]


class OnnxCrossEncoderReranker:
    """ONNX Runtime CPU/GPU cross-encoder reranker (BAAI/bge-reranker-v2-m3 or compatible)."""

    def __init__(
        self,
        model_path_or_id: str = "BAAI/bge-reranker-v2-m3",
        *,
        max_length: int = 512,
        providers: list[str] | None = None,
    ) -> None:
        self.model_name = model_path_or_id
        self._max_length = max_length
        self._providers = providers or ["CPUExecutionProvider"]
        self._session: Any = None
        self._tokenizer: Any = None
        self._fallback = LexicalOverlapReranker()

    def _ensure_loaded(self) -> bool:
        if self._session is not None and self._tokenizer is not None:
            return True
        try:
            from pathlib import Path

            import onnxruntime as ort
            from tokenizers import Tokenizer

            model_dir = Path(self.model_name)
            onnx_file = model_dir / "model.onnx"
            tok_file = model_dir / "tokenizer.json"
            if not onnx_file.exists() or not tok_file.exists():
                return False
            self._session = ort.InferenceSession(str(onnx_file), providers=self._providers)
            self._tokenizer = Tokenizer.from_file(str(tok_file))
            self._tokenizer.enable_truncation(max_length=self._max_length)
            self._tokenizer.enable_padding(length=self._max_length)
            return True
        except Exception:
            return False

    async def rerank(
        self,
        query: str,
        candidates: list[ClauseCandidate],
        *,
        top_k: int = 5,
    ) -> list[ClauseCandidate]:
        if not candidates:
            return []
        if not self._ensure_loaded():
            return await self._fallback.rerank(query, candidates, top_k=top_k)

        import numpy as np

        start = time.perf_counter()
        pairs = [(query, c.text[:1500]) for c in candidates]
        encodings = self._tokenizer.encode_batch(pairs)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if any(inp.name == "token_type_ids" for inp in self._session.get_inputs()):
            inputs["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

        logits = self._session.run(None, inputs)[0]
        flat = logits.reshape(-1).tolist()
        _ = (time.perf_counter() - start) * 1000.0

        scored = [
            replace(c, rerank_score=round(1.0 / (1.0 + math.exp(-float(raw))), 6))
            for c, raw in zip(candidates, flat, strict=True)
        ]
        scored.sort(key=lambda c: (-(c.rerank_score or 0.0), -c.rrf_score, c.clause_id))
        return scored[:top_k]


def build_reranker(backend: str = "lexical", *, model_path: str | None = None) -> Reranker:
    """Instantiate configured cross-encoder or offline deterministic reranker."""
    if backend == "onnx" and model_path:
        return OnnxCrossEncoderReranker(model_path)
    if backend == "onnx":
        return OnnxCrossEncoderReranker()
    return LexicalOverlapReranker()
