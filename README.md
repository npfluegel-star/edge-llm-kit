# edge-llm-kit

A memory-ceiling-aware Python framework for **local RAG + LoRA on an Apple M3 Pro with 18GB
unified memory**. Built so it *can't* OOM: every model load passes a live RAM budget check,
and the LLM context is capped hard at 8,000 tokens.

Only hard dependency is **NumPy** — the heavy ML stack (torch, MLX) is optional and lazy-loaded,
so the core library and the full test suite run instantly without it.

## Two modules

### 1. Local VRAG engine (`edgellm.vrag`)
`query → bge-small embed → in-memory NumPy store (top 30) → bge-reranker-base (best 5) → MLX Qwen2.5 (8k-capped) → answer`

- **Compression is the point:** retrieve 30 coarse matches, let a cross-encoder distill them to the
  5 most relevant chunks, so the LLM prompt — and the KV cache — stay tiny.
- **float32 store, normalized vectors, argpartition top-k** — half the RAM, no full sorts.
- **Hard 8k context cap** truncates retrieved context with the model's own tokenizer (`vrag/llm.py`).

### 2. Local QLoRA fine-tuning (`edgellm.finetune`)
Drives Apple's `mlx_lm.lora` with locked-in guardrails: `batch_size: 1`, `max_seq_length: 2048`,
`grad_checkpoint: true`, `fine_tune_type: lora` over a 4-bit base. Includes a data converter that
turns raw text/JSON into the chat `.jsonl` train/valid/test splits mlx-lm expects.

## Install

```bash
cd ~/edge-llm-kit
uv sync                  # core only (numpy + psutil) — enough for tests + data prep
uv sync --extra rag      # + sentence-transformers, mlx, mlx-lm (downloads models on first use)
uv sync --extra finetune # + mlx, mlx-lm for QLoRA
```

## Use

```bash
# RAG
uv run edge-ingest ./docs --out store.npz
uv run edge-query "what does the auth module do?" --store store.npz

# Fine-tune (data is JSON/JSONL of {"prompt": ..., "completion": ...})
uv run edge-finetune --data raw.jsonl --prep-only          # just write data/ splits
uv run edge-finetune --data raw.jsonl --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit
```

## Tune the ceilings
Everything lives in `edgellm/config.py` and is env-overridable, e.g.:
```bash
EDGE_LLM_MODEL=mlx-community/Qwen2.5-14B-Instruct-4bit EDGE_EST_LLM_GB=8 uv run edge-query "..."
EDGE_MAX_CONTEXT_TOKENS=4000 uv run edge-query "..."   # tighter KV-cache budget
```

## Test
```bash
uv run pytest          # core tests, no heavy deps
```
