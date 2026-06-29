"""In-memory vector store — pure NumPy, cosine similarity.

Why not a server (Chroma/pgvector/etc.)? For a single-user local tool the whole corpus
fits in RAM as one matrix, and a NumPy dot-product over a few hundred-thousand vectors is
sub-millisecond. No daemon, no extra process eating the 18GB budget.

MEMORY NOTES (the whole reason this file is hand-rolled):
- Vectors are stored as **float32**, not float64 — exactly half the RAM for identical recall.
  At 384 dims, 1M chunks ≈ 1.5GB (float32) vs 3GB (float64). This matters on 18GB.
- We keep vectors L2-NORMALIZED, so cosine similarity is a plain dot product (no per-query
  normalization, no division) — fast and allocation-free.
- Top-k uses `np.argpartition` (O(n)) instead of a full `argsort` (O(n log n)): we never
  materialize a fully sorted score array, only the k we return.

A FAISS backend can drop in behind the same interface for >~1M vectors; numpy is the default
because it has zero heavy deps and is plenty for local corpora.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from edgellm import config


def _normalize(mat: np.ndarray) -> np.ndarray:
    """L2-normalize rows; zero rows stay zero (avoids divide-by-zero)."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class VectorStore:
    def __init__(self, dim: int = config.EMBED_DIM) -> None:
        self.dim = dim
        # Pre-typed float32 matrix; grows by vstack on add().
        self._vecs: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self._meta: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._meta)

    def add(self, vecs: np.ndarray, metas: list[dict[str, Any]]) -> None:
        """Add embedded chunks. `vecs` shape (n, dim); `metas[i]` describes row i
        (must include at least {"text": ...})."""
        vecs = np.asarray(vecs, dtype=np.float32)        # force float32 — half the RAM
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}) vectors, got {vecs.shape}")
        if len(metas) != vecs.shape[0]:
            raise ValueError("metas length must match number of vectors")
        self._vecs = np.vstack([self._vecs, _normalize(vecs)])
        self._meta.extend(metas)

    def search(self, query_vec: np.ndarray, top_k: int = config.RETRIEVE_TOP_K) -> list[dict]:
        """Return up to `top_k` nearest chunks by cosine similarity, best first.
        Each result is the chunk's meta dict plus a "score" field."""
        if len(self) == 0:
            return []
        q = _normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))[0]
        scores = self._vecs @ q                           # cosine (vectors are normalized)
        k = min(top_k, scores.shape[0])
        # argpartition gives the top-k indices WITHOUT sorting the rest, then we sort just those k.
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [{**self._meta[i], "score": float(scores[i])} for i in top_idx]

    def save(self, path: str | Path) -> None:
        """Persist to a single .npz (vectors + JSON-encoded metas)."""
        import json

        path = Path(path)
        np.savez_compressed(path, vecs=self._vecs,
                            meta=np.array(json.dumps(self._meta)))

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        import json

        data = np.load(path, allow_pickle=False)
        vecs = data["vecs"].astype(np.float32)
        store = cls(dim=vecs.shape[1] if vecs.size else config.EMBED_DIM)
        store._vecs = vecs
        store._meta = json.loads(str(data["meta"]))
        return store
