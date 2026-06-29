"""Turn raw data into the .jsonl splits mlx-lm expects.

mlx-lm's LoRA trainer reads `train.jsonl` / `valid.jsonl` / `test.jsonl` from a data dir.
It accepts a `chat` schema — one JSON object per line:

    {"messages": [{"role": "system", "content": "..."},
                  {"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}

This module converts raw text/JSON pairs into that schema and writes deterministic splits.
Pure stdlib — no heavy deps, fully unit-testable.

MEMORY NOTE: writing is streamed line-by-line; we never hold more than the in-memory list
of records (themselves small strings), so even large corpora prep without a spike.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable


def to_chat_record(user: str, assistant: str, system: str | None = None) -> dict:
    """One (prompt, completion) pair → an mlx-lm chat record."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": assistant})
    return {"messages": messages}


def from_pairs(pairs: Iterable[tuple[str, str]], system: str | None = None) -> list[dict]:
    """Convert (user, assistant) tuples to chat records."""
    return [to_chat_record(u, a, system) for u, a in pairs]


def from_json(items: Iterable[dict[str, Any]], user_key: str = "prompt",
              assistant_key: str = "completion", system: str | None = None,
              system_key: str | None = None) -> list[dict]:
    """Convert a list of dicts to chat records, pulling user/assistant text from the named
    keys. `system_key` (if given) overrides `system` per-item. Items missing either field
    are skipped (so messy exports don't crash the run)."""
    out: list[dict] = []
    for it in items:
        u, a = it.get(user_key), it.get(assistant_key)
        if not u or not a:
            continue
        sys_text = it.get(system_key) if system_key else system
        out.append(to_chat_record(str(u), str(a), sys_text))
    return out


def write_splits(records: list[dict], outdir: str | Path,
                 ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
                 seed: int = 7) -> dict[str, int]:
    """Shuffle (deterministically) and write train/valid/test.jsonl into `outdir`.
    Returns the count per split. Guarantees valid/test get ≥1 record when possible so
    mlx-lm always has an eval set."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1.0")
    recs = list(records)
    random.Random(seed).shuffle(recs)
    n = len(recs)
    if n == 0:
        raise ValueError("no records to write")

    n_valid = max(1, int(n * ratios[1])) if n >= 3 else 0
    n_test = max(1, int(n * ratios[2])) if n >= 3 else 0
    valid = recs[:n_valid]
    test = recs[n_valid:n_valid + n_test]
    train = recs[n_valid + n_test:]

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        path = outdir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in split:
                f.write(json.dumps(r) + "\n")
        counts[name] = len(split)
    return counts
