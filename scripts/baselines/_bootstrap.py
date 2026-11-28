"""Shared bootstrap for the thin script wrappers under ``scripts/baselines``."""

from __future__ import annotations

import sys
from pathlib import Path


def run(command, argv=None):
    root = Path(__file__).resolve().parents[2]
    source = root / "src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from self_curate.baselines.cli import main

    return main([command, *(sys.argv[1:] if argv is None else argv)])
