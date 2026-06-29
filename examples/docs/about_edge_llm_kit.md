# edge-llm-kit overview

edge-llm-kit is a local RAG and LoRA framework for an Apple M3 Pro with 18GB of unified
memory. It is designed so that it cannot run out of memory: every model load passes a live
RAM budget check, and the language-model context window is capped at 8,000 tokens.

The VRAG engine retrieves the top 30 candidate chunks with a small bge-small embedding
model, then a bge-reranker-base cross-encoder distills those down to the best 5 chunks
before they reach the language model. This heavy compression keeps the KV cache small.

The fine-tuning module drives Apple's mlx-lm LoRA trainer with strict guardrails: batch
size 1, max sequence length 2048, gradient checkpointing on, and a 4-bit quantized base.
