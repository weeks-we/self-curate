"""Write the method x model x domain x seed matrix; every row starts pending."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import run  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run("matrix"))
