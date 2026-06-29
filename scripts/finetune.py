"""edge-finetune — prep raw data into mlx-lm splits and launch guardrailed QLoRA.

    # JSON/JSONL of {"prompt": "...", "completion": "..."} objects:
    uv run edge-finetune --data raw.jsonl --prep-only          # just write data/{train,valid,test}.jsonl
    uv run edge-finetune --data raw.jsonl --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit

Guardrails (batch 1, seq 2048, grad checkpoint, 4-bit LoRA) are enforced in
edgellm.finetune.train.GUARDRAILS regardless of CLI args.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from edgellm import config
from edgellm.finetune import data as data_mod


def _load_raw(path: Path) -> list[dict]:
    """Accept either a JSON array or JSONL (one object per line)."""
    text = path.read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Prep data + run guardrailed local QLoRA.")
    ap.add_argument("--data", required=True, help="raw JSON/JSONL with prompt/completion")
    ap.add_argument("--data-dir", default="data", help="where to write the jsonl splits")
    ap.add_argument("--model", default=config.LLM_MODEL, help="4-bit MLX base model")
    ap.add_argument("--adapter-path", default="adapters")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--user-key", default="prompt")
    ap.add_argument("--assistant-key", default="completion")
    ap.add_argument("--system", default=None)
    ap.add_argument("--prep-only", action="store_true", help="write splits, don't train")
    args = ap.parse_args()

    records = data_mod.from_json(
        _load_raw(Path(args.data)), user_key=args.user_key,
        assistant_key=args.assistant_key, system=args.system)
    counts = data_mod.write_splits(records, args.data_dir)
    print(f"prepared splits in {args.data_dir}: {counts}")

    if args.prep_only:
        return 0

    from edgellm.finetune import train as train_mod  # lazy: needs mlx-lm
    return train_mod.run(model=args.model, data_dir=args.data_dir,
                         adapter_path=args.adapter_path, iters=args.iters)


if __name__ == "__main__":
    raise SystemExit(main())
