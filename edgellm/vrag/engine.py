"""VRAG engine — wires the pieces into one OOM-safe pipeline.

    query → embed → store.search (top 30) → reranker (best 5) → LLM (8k-capped) → answer

MEMORY NOTES:
- Each component (embedder, reranker, LLM) is lazy: RAM is spent only on first use. A
  pure indexing job never loads the reranker or the LLM at all.
- The components are invoked in SEQUENCE within a query, never loaded speculatively. On an
  18GB box all three small-ish models can coexist, but the design keeps the door open to
  unload one before the next on tighter configs.
- The 30→5 compression is what keeps the LLM prompt (and thus the KV cache) small.
"""

from __future__ import annotations

from typing import Any

from edgellm import config
from edgellm.vrag.embedder import Embedder
from edgellm.vrag.reranker import Reranker
from edgellm.vrag.store import VectorStore


class VRAGEngine:
    def __init__(self, store: VectorStore | None = None,
                 embedder: Embedder | None = None,
                 reranker: Reranker | None = None,
                 llm: Any | None = None) -> None:
        # Dependency-injectable for testing (pass fakes); real ones are lazy by default.
        # NOTE: use explicit `is None` — VectorStore defines __len__, so an empty store is
        # falsy and `store or VectorStore()` would wrongly discard an injected empty store.
        self.store = store if store is not None else VectorStore()
        self.embedder = embedder if embedder is not None else Embedder()
        self.reranker = reranker if reranker is not None else Reranker()
        self._llm = llm  # constructed on first query if not injected (keeps import light)

    @property
    def llm(self):
        if self._llm is None:
            from edgellm.vrag.llm import LocalLLM

            self._llm = LocalLLM()
        return self._llm

    def index(self, docs: list[str], metas: list[dict] | None = None) -> int:
        """Embed and store `docs`. `metas[i]` augments doc i (text is added automatically).
        Returns the number of chunks indexed."""
        if not docs:
            return 0
        metas = metas or [{} for _ in docs]
        vecs = self.embedder.encode(docs)
        self.store.add(vecs, [{**m, "text": d} for m, d in zip(metas, docs)])
        return len(docs)

    def query(self, question: str, top_k: int = config.RETRIEVE_TOP_K,
              top_n: int = config.RERANK_TOP_N, max_tokens: int = 512) -> dict:
        """Full pipeline. Returns {"answer", "sources"} where sources are the 5 reranked
        chunks (with scores). No-context corpora return a clear message instead of erroring."""
        qv = self.embedder.encode_one(question)
        raw = self.store.search(qv, top_k=top_k)          # coarse: top 30
        if not raw:
            return {"answer": "No documents indexed.", "sources": []}
        best = self.reranker.rerank(question, raw, top_n=top_n)  # precise: best 5
        answer = self.llm.generate(
            question, [c["text"] for c in best], max_tokens=max_tokens)
        return {"answer": answer, "sources": best}
