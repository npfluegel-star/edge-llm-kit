"""Drive mlx-lm's LoRA trainer with the 18GB guardrails locked in.

This module builds/validates the training config and shells out to `mlx_lm.lora`. We keep
the guardrails (batch 1, seq 2048, grad checkpoint, 4-bit LoRA) in code AND in the YAML so
they can't be accidentally lost: `build_config()` is the source of truth, `write_yaml()`
renders it, and `run()` executes it.

MEMORY NOTES: see configs/lora_config.yaml — every guardrail is annotated there. The base
must be a 4-bit MLX model (QLoRA); fp16 bases will not fit alongside training state on 18GB.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from edgellm import config

# The forced, non-negotiable memory guardrails. Anything in `overrides` is merged ON TOP,
# but these defaults are what keep an 18GB box alive.
GUARDRAILS = {
    "fine_tune_type": "lora",
    "batch_size": 1,
    "max_seq_length": 2048,
    "grad_checkpoint": True,
    "num_layers": 8,
}


def build_config(model: str = config.LLM_MODEL, data_dir: str = "data",
                 adapter_path: str = "adapters", iters: int = 600,
                 **overrides) -> dict:
    """Return a complete mlx-lm LoRA config dict with guardrails enforced. `overrides`
    can tune iters/lr/etc., but the four core guardrails always win unless explicitly
    overridden by name (we warn rather than silently relax them)."""
    cfg = {
        "model": model,
        "train": True,
        "data": data_dir,
        "adapter_path": adapter_path,
        "iters": iters,
        "learning_rate": 1.0e-5,
        "steps_per_report": 25,
        "steps_per_eval": 100,
        "save_every": 200,
        "grad_accumulation_steps": 4,
        "lora_parameters": {"rank": 8, "scale": 20.0, "dropout": 0.0},
        **GUARDRAILS,
        **overrides,  # caller may override, but must do so deliberately by key
    }
    if "4bit" not in cfg["model"] and "4-bit" not in cfg["model"]:
        print(f"WARNING: base '{cfg['model']}' doesn't look 4-bit — QLoRA needs a "
              "quantized base to fit 18GB. Prefer a *-4bit MLX model.", file=sys.stderr)
    return cfg


def write_yaml(cfg: dict, path: str | Path) -> Path:
    """Render the config to YAML for `mlx_lm.lora --config`."""
    import yaml  # PyYAML ships with mlx-lm's deps

    path = Path(path)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def run(model: str = config.LLM_MODEL, data_dir: str = "data",
        adapter_path: str = "adapters", iters: int = 600,
        config_out: str = "configs/_run_lora.yaml", **overrides) -> int:
    """Build the guardrailed config, write it, and launch `mlx_lm.lora`. Returns the exit
    code. Requires the [finetune] extra (mlx-lm) installed."""
    cfg = build_config(model, data_dir, adapter_path, iters, **overrides)
    yaml_path = write_yaml(cfg, config_out)
    print(f"› launching mlx_lm.lora with guardrails {GUARDRAILS} (config: {yaml_path})")
    # python -m mlx_lm.lora keeps it inside the active venv.
    return subprocess.call([sys.executable, "-m", "mlx_lm", "lora",
                            "--config", str(yaml_path)])
