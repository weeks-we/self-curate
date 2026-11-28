"""Emit a final-evaluation job.  Benchmarks must be locked and approved.

Actual grading stays with the existing official runners; this script only binds
the receipt, the benchmark list and the config hash into one job file.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import run  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run("emit-eval-job"))
