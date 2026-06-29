"""Bi-encoder embedder — BAAI/bge-small-en-v1.5 (384-dim, ~130MB).

The bge-small model is the deliberate choice: tiny RAM footprint, fast on MPS/CPU, and
strong retrieval recall. We pay the embedding cost ONCE at index time; queries embed a
single string.

MEMORY NOTES:
- `sentence_transformers` (and torch) are imported lazily inside `_load()` so importing
  this module — or running the test suite — costs nothing until you actually embed.
- `guard()` runs before the model loads, so a tight machine refuses cleanly.
- Encoding is done in capped batches (`EMBED_BATCH_SIZE`): peak RAM scales with batch size,
  not corpus size, so you can index a huge folder without a spike.
- Output is float32 + L2-normalized to match the store (cosine = dot product).
"""

from __future__ import annotations

import numpy as np

from edgellm import config, memory


class Embedder:
    def __init__(self, model_name: str = config.EMBED_MODEL,
                 batch_size: int = config.EMBED_BATCH_SIZE) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None  # lazy

    def _load(self):
        if self._model is None:
            memory.guard(config.EST_EMBED_GB, f"embedder {self.model_name}")
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed a list of strings → (n, dim) float32, L2-normalized."""
        model = self._load()
        # normalize_embeddings=True → unit vectors; batch_size caps peak memory.
        vecs = model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]
