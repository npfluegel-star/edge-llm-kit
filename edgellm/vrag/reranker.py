"""Cross-encoder re-ranker — BAAI/bge-reranker-base (~280MB).

This is the heart of "heavy context compression." The bi-encoder retrieval (store.search)
is fast but coarse — it embeds query and doc SEPARATELY. A cross-encoder reads the
(query, doc) PAIR jointly and scores true relevance far more accurately. We use it to take
the top ~30 raw vector matches and distill them to the absolute best 5 chunks before they
ever reach the LLM.

Why this saves memory: the LLM's KV cache grows with context length. Feeding 30 chunks
would blow past the 8k token cap; 5 high-precision chunks keep the prompt small AND raise
answer quality. Compression here = both cheaper and better.

MEMORY NOTES:
- Lazy import + `guard()` before load (no cost until used).
- We only ever score `len(candidates)` pairs (≈30), so the cross-encoder's higher per-pair
  cost is negligible — it runs once per query over a tiny set.
"""

from __future__ import annotations

from edgellm import config, memory


class Reranker:
    def __init__(self, model_name: str = config.RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model = None  # lazy

    def _load(self):
        if self._model is None:
            memory.guard(config.EST_RERANKER_GB, f"reranker {self.model_name}")
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[dict],
               top_n: int = config.RERANK_TOP_N) -> list[dict]:
        """Re-score `candidates` (each a dict with a "text" field, e.g. from
        VectorStore.search) against `query` and return the best `top_n`, best first,
        each with an added "rerank_score"."""
        if not candidates:
            return []
        model = self._load()
        pairs = [(query, c["text"]) for c in candidates]
        scores = model.predict(pairs)  # one joint forward pass per pair (~30 total)
        ranked = sorted(
            ({**c, "rerank_score": float(s)} for c, s in zip(candidates, scores)),
            key=lambda c: c["rerank_score"], reverse=True)
        return ranked[:top_n]
