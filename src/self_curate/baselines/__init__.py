"""Reproducible data-selection baselines around the fixed EXP001 SFT protocol.

This package is deliberately independent of the three-role / inner-search
machinery: a baseline only turns a frozen candidate pool into a frozen set of
sample IDs (static track) or a frozen sequence of training decisions (online
track).  It never changes the trainer, the evaluator or the budget meter.

Nothing here downloads weights, calls paid APIs or starts GPU work.  Backends
that need them are explicit classes that fail with ``BLOCKED_RESOURCE``.
"""

from .errors import BaselineError, Codes

__all__ = ["BaselineError", "Codes"]
