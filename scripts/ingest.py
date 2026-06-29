"""edge-ingest — chunk a folder of text/markdown files and build a vector store.

    uv run edge-ingest ./docs --out store.npz

Memory: files are chunked + embedded in capped batches (see Embedder), and the store is
plain float32, so indexing a large folder stays within budget.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from edgellm.vrag.engine import VRAGEngine

_TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".py", ".json"}


def _chunk(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """Simple character-window chunker with overlap. Keeps chunks small so retrieval is
    granular and the reranker has clean candidates."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step) if text[i:i + size].strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Index a folder into a local vector store.")
    ap.add_argument("folder", help="folder of text/markdown files to index")
    ap.add_argument("--out", default="store.npz", help="output store path (.npz)")
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=100)
    args = ap.parse_args()

    engine = VRAGEngine()
    docs: list[str] = []
    metas: list[dict] = []
    for path in sorted(Path(args.folder).rglob("*")):
        if path.suffix.lower() not in _TEXT_EXT or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for j, ch in enumerate(_chunk(text, args.chunk_size, args.overlap)):
            docs.append(ch)
            metas.append({"source": str(path), "chunk": j})

    n = engine.index(docs, metas)
    engine.store.save(args.out)
    print(f"indexed {n} chunks from {args.folder} → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
