"""Central hardware ceilings + model ids — the ONE place to tune for the box.

Everything here is sized for an Apple M3 Pro with **18GB of unified memory** shared
between the OS, your apps, and every model this framework loads. The numbers below are
deliberately conservative: on unified memory there is no separate VRAM, so a model that
"fits" on paper can still thrash the whole machine. Override any value via env var.
"""

from __future__ import annotations

import os


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _i(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _s(name: str, default: str) -> str:
    return os.environ.get(name, default)


# ── Hardware ceilings ────────────────────────────────────────────────────────────
TOTAL_UNIFIED_MEMORY_GB = _f("EDGE_TOTAL_RAM_GB", 18.0)
# Never let resident model weights + KV cache claim more than this. The gap to 18GB is
# headroom for the OS, the Python heap, NumPy buffers, and whatever else you're running.
SAFE_MODEL_BUDGET_GB = _f("EDGE_MODEL_BUDGET_GB", 12.0)
# Hard floor we keep free at all times; if a load would dip below it, we ABORT (no swap
# death). 2.5GB is a realistic macOS headroom floor: low enough that the tiny embedder /
# reranker (~0.3–0.5GB) still load on a busy machine, high enough that a multi-GB LLM load
# is correctly refused when RAM is tight (the actual OOM risk). Raise it if you want a
# bigger safety margin; lower only if you know what you're doing.
OS_RESERVE_GB = _f("EDGE_OS_RESERVE_GB", 2.5)

# The single most important OOM lever: KV-cache memory grows linearly with context length,
# so we cap the LLM's context window HARD. 8k tokens is plenty once the reranker has
# distilled retrieval down to the best 5 chunks.
MAX_CONTEXT_TOKENS = _i("EDGE_MAX_CONTEXT_TOKENS", 8000)
# Tokens reserved for the model's own answer (so context truncation leaves room to generate).
GENERATION_RESERVE_TOKENS = _i("EDGE_GEN_RESERVE_TOKENS", 1024)

# ── Models (small + quantized BY DESIGN) ─────────────────────────────────────────
# Embedder: 384-dim, ~130MB. Tiny RAM, fast, good enough for retrieval recall.
EMBED_MODEL = _s("EDGE_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = _i("EDGE_EMBED_DIM", 384)
# Cross-encoder re-ranker, ~280MB. Heavier per-pair than the bi-encoder but we only ever
# score a handful of (query, doc) pairs, so it's cheap and massively improves precision.
RERANKER_MODEL = _s("EDGE_RERANKER_MODEL", "BAAI/bge-reranker-base")
# Generation LLM via MLX, 4-bit. 7B-4bit ≈ 4.5GB resident. The 14B-4bit (≈8GB) also fits
# under SAFE_MODEL_BUDGET_GB on 18GB, but only comfortably when nothing else big is loaded —
# set EDGE_LLM_MODEL=mlx-community/Qwen2.5-14B-Instruct-4bit to opt in.
LLM_MODEL = _s("EDGE_LLM_MODEL", "mlx-community/Qwen2.5-7B-Instruct-4bit")

# ── Retrieval / compression knobs ────────────────────────────────────────────────
RETRIEVE_TOP_K = _i("EDGE_RETRIEVE_TOP_K", 30)   # raw vector matches pulled from the store
RERANK_TOP_N = _i("EDGE_RERANK_TOP_N", 5)        # distilled down to this before the LLM
EMBED_BATCH_SIZE = _i("EDGE_EMBED_BATCH", 32)    # cap batch → bounds peak RAM while embedding

# ── Rough resident-size estimates (GB) used by the memory guard before a load ─────
# Approximate; the point is to refuse a load that would clearly blow the budget, not to be
# exact. Override if you swap models.
EST_EMBED_GB = _f("EDGE_EST_EMBED_GB", 0.3)
EST_RERANKER_GB = _f("EDGE_EST_RERANKER_GB", 0.5)
# 7B-4bit ≈ 4.5GB; bump for 14B. Tweak via env to match your chosen LLM.
EST_LLM_GB = _f("EDGE_EST_LLM_GB", 5.0)
