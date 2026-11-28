"""Cross-encoder reranking strictly over RLS-authorized retrieval candidates."""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from citeright.db.retrieval import ClauseCandidate, extract_clause_suffixes


def _has_onnx_reranker_files(p: Path) -> bool:
    has_onnx = any(
        (p / rel).exists() for rel in ("model_quant.onnx", "onnx/model_int8.onnx", "model.onnx", "onnx/model.onnx")
    )
    has_tok = any((p / rel).exists() for rel in ("tokenizer.json", "onnx/tokenizer.json"))
    return has_onnx and has_tok


def default_local_onnx_reranker_dir() -> Path | None:
    """Resolve locally cached ONNX cross-encoder directory if available."""
    env_dir = os.environ.get("CITERIGHT_RERANK_MODEL_DIR")
    if env_dir:
        p = Path(env_dir)
        if _has_onnx_reranker_files(p):
            return p
    local_base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))) / "citeright" / "models"
    for base in (local_base, Path.home() / ".cache" / "citeright" / "models"):
        for candidate_name in ("bge-reranker-v2-m3-onnx", "bge-reranker-base-onnx"):
            p = base / candidate_name
            if _has_onnx_reranker_files(p):
                return p
    return None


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


def _candidate_text_for_rerank(
    cand: ClauseCandidate, *, contextual: bool = False, max_chars: int | None = None
) -> str:
    if contextual:
        heads = " > ".join(cand.heading_path)
        body = f"[{cand.doc_title} | {cand.official_ref} | {heads}] {cand.text}"
    else:
        body = cand.text
    return body[:max_chars] if max_chars is not None else body


class LexicalOverlapReranker:
    """Fast deterministic zero-network reranker used in offline tests and fallback paths."""

    model_name = "lexical-overlap-rerank-v1"

    async def rerank(
        self,
        query: str,
        candidates: list[ClauseCandidate],
        *,
        top_k: int = 5,
        contextual: bool = False,
    ) -> list[ClauseCandidate]:
        scored = [
            replace(
                cand,
                rerank_score=_lexical_overlap_score(
                    query,
                    replace(cand, text=_candidate_text_for_rerank(cand, contextual=contextual))
                    if contextual
                    else cand,
                ),
            )
            for cand in candidates
        ]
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
        self._pad_id: int = 1
        self._input_names: set[str] = set()
        self._fallback = LexicalOverlapReranker()

    def _ensure_loaded(self) -> bool:
        if self._session is not None and self._tokenizer is not None:
            return True
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            model_dir = Path(self.model_name)
            onnx_file = next(
                (
                    model_dir / rel
                    for rel in ("model_quant.onnx", "onnx/model_int8.onnx", "model.onnx", "onnx/model.onnx")
                    if (model_dir / rel).exists()
                ),
                None,
            )
            tok_file = next(
                (
                    model_dir / rel
                    for rel in ("tokenizer.json", "onnx/tokenizer.json")
                    if (model_dir / rel).exists()
                ),
                None,
            )
            if onnx_file is None or tok_file is None:
                return False
            self._session = ort.InferenceSession(str(onnx_file), providers=self._providers)
            self._tokenizer = Tokenizer.from_file(str(tok_file))
            self._tokenizer.enable_truncation(max_length=self._max_length)
            self._tokenizer.no_padding()
            pad_id = self._tokenizer.token_to_id("<pad>")
            if pad_id is None:
                pad_id = self._tokenizer.token_to_id("[PAD]")
            self._pad_id = 1 if pad_id is None else int(pad_id)
            self._input_names = {inp.name for inp in self._session.get_inputs()}
            return True
        except Exception:
            return False

    async def rerank(
        self,
        query: str,
        candidates: list[ClauseCandidate],
        *,
        top_k: int = 5,
        contextual: bool = False,
    ) -> list[ClauseCandidate]:
        if not candidates:
            return []
        if not self._ensure_loaded():
            self.model_name = self._fallback.model_name
            return await self._fallback.rerank(query, candidates, top_k=top_k, contextual=contextual)

        import numpy as np

        start = time.perf_counter()
        pad_id = getattr(self, "_pad_id", 1)
        input_names = getattr(self, "_input_names", {"input_ids", "attention_mask"})
        pairs = [(query, _candidate_text_for_rerank(c, contextual=contextual, max_chars=1500)) for c in candidates]
        encodings = self._tokenizer.encode_batch(pairs)
        order = sorted(range(len(encodings)), key=lambda idx: len(encodings[idx].ids))
        flat = [0.0] * len(pairs)
        batch_size = 8
        for off in range(0, len(order), batch_size):
            batch_idx = order[off : off + batch_size]
            max_len = max(1, max(len(encodings[i].ids) for i in batch_idx))
            input_ids = np.array(
                [encodings[i].ids + [pad_id] * (max_len - len(encodings[i].ids)) for i in batch_idx],
                dtype=np.int64,
            )
            attention_mask = np.array(
                [
                    encodings[i].attention_mask + [0] * (max_len - len(encodings[i].attention_mask))
                    for i in batch_idx
                ],
                dtype=np.int64,
            )
            inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in input_names:
                inputs["token_type_ids"] = np.array(
                    [encodings[i].type_ids + [0] * (max_len - len(encodings[i].type_ids)) for i in batch_idx],
                    dtype=np.int64,
                )
            logits = self._session.run(None, inputs)[0]
            for orig_i, val in zip(batch_idx, logits.reshape(-1).tolist(), strict=True):
                flat[orig_i] = float(val)
        _ = (time.perf_counter() - start) * 1000.0

        scored = [
            replace(c, rerank_score=round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw)))), 6))
            for c, raw in zip(candidates, flat, strict=True)
        ]
        scored.sort(
            key=lambda c: (-(c.rerank_score or 0.0), -c.rrf_score, -c.effective_from.toordinal(), c.clause_id)
        )
        return scored[:top_k]


def build_reranker(backend: str = "lexical", *, model_path: str | None = None) -> Reranker:
    """Instantiate configured cross-encoder or offline deterministic reranker."""
    if backend == "onnx" and model_path:
        return OnnxCrossEncoderReranker(model_path)
    if backend == "onnx":
        discovered = default_local_onnx_reranker_dir()
        if discovered is not None:
            return OnnxCrossEncoderReranker(str(discovered))
        return OnnxCrossEncoderReranker()
    return LexicalOverlapReranker()
