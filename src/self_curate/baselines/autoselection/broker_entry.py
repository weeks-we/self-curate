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
from pathlib import Path

from ..errors import BaselineError, Codes
from .broker import build_evaluator as build_ordinary_evaluator


def build_evaluator(*, config, pool, ledger, resume=False):
    runtime = config.get("runtime") or {}
    ordinary_config = config
    if runtime.get("ordinary_config"):
        from ..common import read_json
        ordinary_config = read_json(runtime["ordinary_config"])
        if not ordinary_config.get("approved"):
            raise BaselineError(Codes.INVALID_CONFIG, "Candidate ordinary config is not approved")
    elif "model" not in config:
        # The formal baseline config is not itself an ordinary framework config.
        # Derive the minimal ordinary training view from its explicit frozen
        # experiment/training blocks; assets still decide whether real training
        # and the frozen dev evaluator can execute.
        experiment = config.get("experiment") or {}
        model = experiment.get("primary_model")
        if not model:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Baseline broker requires runtime.ordinary_config")
        import copy as _copy
        ordinary_config = _copy.deepcopy(config)
        ordinary_config["model"] = model
        ordinary_config["domains"] = (config.get("data") or {}).get("domains") or \
            [(config.get("experiment") or {}).get("domain")] or ["coding"]
        ordinary_config["seed"] = (experiment.get("seeds") or [42])[0]
        ordinary_config["approved"] = bool((config.get("approvals") or {}).get("approved"))
        training = _copy.deepcopy(ordinary_config.get("training") or {})
        training.setdefault("max_length", training.get("max_seq_length"))
        training.setdefault("global_batch_size", training.get("effective_update_batch"))
        ordinary_config["training"] = training
    import copy
    ordinary_config = copy.deepcopy(ordinary_config)
    ordinary_config["training"]["epochs"] = int(config["training"].get("epochs_static", 1))
    bindings = os.environ.get("SELF_CURATE_BINDINGS") or runtime.get("bindings")
    evaluator_module = os.environ.get("SELF_CURATE_DEV_EVALUATOR") or runtime.get("dev_evaluator_module")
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
    dev_evaluator = module.build_dev_evaluator(ordinary_config, backend)
    initial_hash = backend.initial(ordinary_config).get("identity")
    if not initial_hash:
        raise BaselineError(Codes.INTEGRITY, "Initial checkpoint has no identity")
    return build_ordinary_evaluator(
        config=config,
        ordinary_config=ordinary_config,
        pool=pool,
        ledger=ledger,
        backend=backend,
        dev_evaluator=dev_evaluator,
        output=runtime.get("candidate_output") or str(Path(runtime.get("output_root") or "runs/autoselection") / "autoselection"),
        initial_hash=initial_hash,
        resume=resume,
    )
