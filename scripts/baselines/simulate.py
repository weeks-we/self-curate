"""Synthetic online-selection check for UDS / random-dynamic.

Synthetic logits and pool IDs: an engineering check, never a method result.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import run  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run("simulate-online"))
