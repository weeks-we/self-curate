"""Write/refresh the experiment matrix.

This script never launches a matrix.  ``matrix`` writes every row as ``pending``;
formal runs are started one job at a time by the operator after the approval
gates in ``docs/baselines/reproduce.md``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import run  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run("matrix"))
