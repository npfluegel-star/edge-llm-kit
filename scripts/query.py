"""edge-query — ask a question against a saved vector store via the full VRAG pipeline.

    uv run edge-query "what does X do?" --store store.npz

Runs: embed → top-30 retrieve → rerank to 5 → 8k-capped LLM answer.
"""

from __future__ import annotations

import argparse

from edgellm.vrag.engine import VRAGEngine
from edgellm.vrag.store import VectorStore


def main() -> int:
    ap = argparse.ArgumentParser(description="Query a local vector store.")
    ap.add_argument("question")
    ap.add_argument("--store", default="store.npz", help="store path from edge-ingest")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    engine = VRAGEngine(store=VectorStore.load(args.store))
    result = engine.query(args.question, max_tokens=args.max_tokens)

    print("\n=== ANSWER ===\n")
    print(result["answer"])
    print("\n=== SOURCES (reranked top 5) ===")
    for i, s in enumerate(result["sources"], 1):
        src = s.get("source", "?")
        score = s.get("rerank_score")
        print(f"  {i}. {src}" + (f"  (rerank {score:.3f})" if score is not None else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
