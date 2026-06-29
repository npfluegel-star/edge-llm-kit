"""Engine orchestration, proven with injected fakes (no model downloads)."""

import numpy as np

from edgellm.vrag.engine import VRAGEngine
from edgellm.vrag.store import VectorStore


class FakeEmbedder:
    def encode(self, texts):
        return np.array([[len(t) % 7 + 1.0, 1.0] for t in texts], dtype=np.float32)

    def encode_one(self, t):
        return self.encode([t])[0]


class FakeReranker:
    def rerank(self, query, candidates, top_n=5):
        return [{**c, "rerank_score": 1.0 / (i + 1)} for i, c in enumerate(candidates)][:top_n]


class FakeLLM:
    def generate(self, question, context_chunks, max_tokens=512):
        return f"answer from {len(context_chunks)} chunks"


def _engine():
    return VRAGEngine(store=VectorStore(dim=2), embedder=FakeEmbedder(),
                      reranker=FakeReranker(), llm=FakeLLM())


def test_injected_empty_store_is_kept():
    # Regression: VectorStore.__len__ makes an empty store falsy; injection must still win.
    s = VectorStore(dim=2)
    eng = VRAGEngine(store=s, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=FakeLLM())
    assert eng.store is s


def test_pipeline_compresses_30_to_5():
    eng = _engine()
    n = eng.index([f"doc {i}" for i in range(40)])
    assert n == 40
    res = eng.query("anything", top_k=30, top_n=5)
    assert len(res["sources"]) == 5          # 30 retrieved → 5 reranked
    assert res["answer"] == "answer from 5 chunks"


def test_query_on_empty_corpus_is_graceful():
    res = _engine().query("hello?")
    assert res["sources"] == [] and "No documents" in res["answer"]
