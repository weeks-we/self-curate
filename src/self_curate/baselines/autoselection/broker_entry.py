"""CLI entry for the public candidate-SFT broker.

Required environment for *execution* (not for importing this module):

* ``SELF_CURATE_BINDINGS``: server bindings JSON accepted by ``ServerBackend``;
* ``SELF_CURATE_DEV_EVALUATOR``: import path of a module exposing
  ``build_dev_evaluator(config, backend) -> callable(model_ref) -> metrics``.

The frozen development evaluator must return ``{"selection_dev": ...}`` and must
not read the final benchmark.  Missing env blocks execution only.
"""

from __future__ import annotations

import importlib
import os

from ..errors import BaselineError, Codes
from .broker import build_evaluator as build_ordinary_evaluator


def build_evaluator(*, config, pool, ledger):
    bindings = os.environ.get("SELF_CURATE_BINDINGS")
    evaluator_module = os.environ.get("SELF_CURATE_DEV_EVALUATOR")
    if not bindings or not evaluator_module:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Candidate broker needs SELF_CURATE_BINDINGS and SELF_CURATE_DEV_EVALUATOR",
        )
    from ...experiments.ordinary.backend import ServerBackend

    backend = ServerBackend(bindings)
    module = importlib.import_module(evaluator_module)
    if not hasattr(module, "build_dev_evaluator"):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Dev evaluator module exposes no build_dev_evaluator")
    dev_evaluator = module.build_dev_evaluator(config, backend)
    initial_hash = backend.initial(config).get("identity")
    if not initial_hash:
        raise BaselineError(Codes.INTEGRITY, "Initial checkpoint has no identity")
    return build_ordinary_evaluator(
        config=config,
        pool=pool,
        ledger=ledger,
        backend=backend,
        dev_evaluator=dev_evaluator,
        output=config.get("output") or "runs/autoselection",
        initial_hash=initial_hash,
    )
