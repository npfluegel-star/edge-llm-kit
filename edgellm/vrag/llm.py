"""Generation LLM via Apple MLX — Qwen2.5 (4-bit).

This is the largest resident model in the pipeline and the one that can OOM the machine,
so it carries the strictest guardrails:

MEMORY NOTES (read before changing anything):
- `mlx_lm` is imported lazily; `guard()` runs before the (multi-GB) weights load.
- HARD CONTEXT CAP: the KV cache grows linearly with the number of tokens in context, so
  we cap total prompt tokens at `MAX_CONTEXT_TOKENS` (8k) and TRUNCATE the retrieved chunks
  with the model's own tokenizer to fit `MAX_CONTEXT_TOKENS - GENERATION_RESERVE_TOKENS`.
  This is the single defense that keeps a long retrieval from blowing up the cache.
- 4-bit weights (the model id ends in `-4bit`) ≈ ¼ the RAM of fp16, by design.
- One model instance, reused across calls (loading is the expensive part).
"""

from __future__ import annotations

from edgellm import config, memory

_SYSTEM_DEFAULT = (
    "You are a precise local assistant. Answer the question using ONLY the provided "
    "context. If the context is insufficient, say so plainly. Be concise.")


class LocalLLM:
    def __init__(self, model_name: str = config.LLM_MODEL,
                 max_context_tokens: int = config.MAX_CONTEXT_TOKENS) -> None:
        self.model_name = model_name
        self.max_context_tokens = max_context_tokens
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is None:
            memory.guard(config.EST_LLM_GB, f"LLM {self.model_name}")
            from mlx_lm import load

            self._model, self._tokenizer = load(self.model_name)
        return self._model, self._tokenizer

    def _count_tokens(self, text: str) -> int:
        _, tok = self._load()
        return len(tok.encode(text))

    def _fit_context(self, chunks: list[str], budget_tokens: int) -> list[str]:
        """Greedily keep whole chunks (already ranked best-first) until the token budget
        is exhausted. Guarantees the assembled context never exceeds the cap — the KV
        cache stays bounded regardless of how much was retrieved."""
        _, tok = self._load()
        kept: list[str] = []
        used = 0
        for ch in chunks:
            n = len(tok.encode(ch))
            if used + n > budget_tokens:
                # If even the first chunk is too big, hard-truncate it to what's left.
                if not kept and budget_tokens > 0:
                    ids = tok.encode(ch)[:budget_tokens]
                    kept.append(tok.decode(ids))
                break
            kept.append(ch)
            used += n
        return kept

    def generate(self, question: str, context_chunks: list[str],
                 system: str | None = None, max_tokens: int = 512) -> str:
        """Answer `question` grounded in `context_chunks`, enforcing the hard context cap."""
        model, tok = self._load()
        from mlx_lm import generate as mlx_generate

        system = system or _SYSTEM_DEFAULT
        # Reserve room for the system prompt + question + the answer, then give the rest
        # of the 8k budget to context — and truncate context to fit it.
        overhead = self._count_tokens(system) + self._count_tokens(question)
        ctx_budget = max(
            0, self.max_context_tokens - config.GENERATION_RESERVE_TOKENS - overhead)
        fitted = self._fit_context(context_chunks, ctx_budget)
        context = "\n\n---\n\n".join(fitted) if fitted else "(no context retrieved)"

        user = f"Context:\n{context}\n\nQuestion: {question}"
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        # Use the chat template when available so Qwen gets its expected formatting.
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            prompt = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"{system}\n\n{user}\n\nAnswer:"

        return mlx_generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
