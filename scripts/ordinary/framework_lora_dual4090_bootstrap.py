#!/usr/bin/env python3
"""Copy-paste entry for the dual4090 first-server bootstrap.

Examples (from the repository root with the rsi environment active):

  python scripts/ordinary/framework_lora_dual4090_bootstrap.py check --root "$PWD/lab24"
  python scripts/ordinary/framework_lora_dual4090_bootstrap.py run --root "$PWD/lab24" --steps cpu
  ROLE_GPU_UUID=... COMPUTE_GPU_UUID=... \
    python scripts/ordinary/framework_lora_dual4090_bootstrap.py run --root "$PWD/lab24" --steps all
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_CODE / "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("NVIDIA_VISIBLE_DEVICES", "")

from self_curate.experiments.ordinary.framework_dual4090_bootstrap import main


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
