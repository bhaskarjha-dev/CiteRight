"""Batch embedding helper with local SHA-256 disk cache outside git."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol


class EmbeddingBackend(Protocol):
    """Protocol for embedding text chunks into 768-dimensional vectors."""

    model_name: str

    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class DiskEmbeddingCache:
    """Content-addressed (text_sha256, model_id) JSONL cache stored outside git."""

    def __init__(self, cache_path: Path) -> None:
        self._path = cache_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, list[float]] = {}
        if self._path.exists():
            for line in self._path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                self._index[str(rec["key"])] = [float(x) for x in rec["vector"]]

    @staticmethod
    def _key(text_sha256: str, model_id: str) -> str:
        return f"{model_id}:{text_sha256}"

    def get(self, text_sha256: str, model_id: str) -> list[float] | None:
        return self._index.get(self._key(text_sha256, model_id))

    def put_many(self, items: list[tuple[str, str, list[float]]]) -> None:
        with self._path.open("a", encoding="utf-8") as fh:
            for sha, model_id, vec in items:
                k = self._key(sha, model_id)
                if k in self._index:
                    continue
                self._index[k] = vec
                fh.write(json.dumps({"key": k, "vector": vec}) + "\n")


async def embed_clauses_with_cache(
    clauses: list[dict[str, object]],
    backend: EmbeddingBackend,
    cache: DiskEmbeddingCache,
    *,
    batch_size: int = 32,
) -> int:
    """Populate `embedding` and `embedding_model` on clauses, skipping already-cached hashes."""
    pending_idx: list[int] = []
    pending_texts: list[str] = []

    for i, c in enumerate(clauses):
        sha = str(c["text_sha256"])
        cached = cache.get(sha, backend.model_name)
        if cached is not None:
            c["embedding"] = cached
            c["embedding_model"] = backend.model_name
        else:
            pending_idx.append(i)
            pending_texts.append(str(c["text"]))

    computed = 0
    for start in range(0, len(pending_idx), batch_size):
        chunk_indices = pending_idx[start : start + batch_size]
        chunk_texts = pending_texts[start : start + batch_size]
        vectors = await backend.embed_batch(chunk_texts)
        to_cache: list[tuple[str, str, list[float]]] = []
        for idx, vec in zip(chunk_indices, vectors, strict=True):
            clauses[idx]["embedding"] = vec
            clauses[idx]["embedding_model"] = backend.model_name
            to_cache.append((str(clauses[idx]["text_sha256"]), backend.model_name, vec))
            computed += 1
        cache.put_many(to_cache)
    return computed
