"""The OOM tripwire.

On unified memory there is no separate VRAM and macOS will happily start swapping (then
get sluggish, then kill processes) if you over-commit. This module is the single choke
point every heavy model load passes through: it checks LIVE available RAM and refuses the
load with a clear `MemoryCeilingError` rather than letting the machine thrash.

Cheap, no heavy deps (psutil only, with a conservative fallback).
"""

from __future__ import annotations

from edgellm import config


class MemoryCeilingError(RuntimeError):
    """Raised when an operation would push the machine past its safe memory ceiling."""


def available_ram_gb() -> float:
    """Currently-available RAM in GB. Uses psutil when present; otherwise falls back to a
    deliberately PESSIMISTIC estimate so we err toward refusing, never toward OOM."""
    try:
        import psutil

        return psutil.virtual_memory().available / (1024 ** 3)
    except Exception:  # noqa: BLE001 — psutil missing or unreadable → assume tight
        # Pessimistic fallback: assume only the OS reserve is free. This makes guard()
        # refuse big loads when we genuinely can't measure, which is the safe default.
        return config.OS_RESERVE_GB


def fits_budget(est_gb: float) -> bool:
    """True if loading something of ~`est_gb` keeps us within BOTH ceilings:
    the static model budget and the live OS-reserve floor."""
    if est_gb > config.SAFE_MODEL_BUDGET_GB:
        return False
    return (available_ram_gb() - est_gb) >= config.OS_RESERVE_GB


def guard(est_gb: float, label: str) -> None:
    """Call BEFORE loading a model / allocating a big buffer. Raises MemoryCeilingError
    (with actionable numbers) instead of risking an OOM kill. `est_gb` is the rough
    resident size of what you're about to load; `label` names it for the error message."""
    avail = available_ram_gb()
    if est_gb > config.SAFE_MODEL_BUDGET_GB:
        raise MemoryCeilingError(
            f"{label}: estimated {est_gb:.1f}GB exceeds the model budget "
            f"({config.SAFE_MODEL_BUDGET_GB:.1f}GB). Use a smaller/quantized model.")
    if (avail - est_gb) < config.OS_RESERVE_GB:
        raise MemoryCeilingError(
            f"{label}: only {avail:.1f}GB free; loading ~{est_gb:.1f}GB would leave "
            f"<{config.OS_RESERVE_GB:.1f}GB OS reserve. Free memory (close apps / unload "
            f"another model) and retry.")


def est_kv_cache_gb(n_tokens: int, n_layers: int = 28, n_kv_heads: int = 4,
                    head_dim: int = 128, bytes_per_elem: int = 2) -> float:
    """Rough KV-cache size for a decoder LLM at a given context length. This is the term
    that grows with context — the reason MAX_CONTEXT_TOKENS exists. Defaults approximate a
    7B-class model with grouped-query attention (4 KV heads). 2 bytes/elem = fp16 cache.

    cache = 2 (K and V) × layers × kv_heads × head_dim × tokens × bytes
    """
    elems = 2 * n_layers * n_kv_heads * head_dim * max(0, n_tokens)
    return (elems * bytes_per_elem) / (1024 ** 3)
