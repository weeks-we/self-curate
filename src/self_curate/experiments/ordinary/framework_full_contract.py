"""External contract for site-provided Full-model NICE evaluators.

The project's built-in ``framework_nice_evaluator`` is a frozen-base LoRA M=1
evaluator; Formal Full runs (full-parameter checkpoints, M=4) must use a site
provided Full evaluator instead.  This module makes that boundary explicit and
validates the small contract before/after a Full NICE call; no fixture or tiny
fallback is ever produced here.

Site module contract
--------------------
* module constant ``NICE_EVALUATOR_CONTRACT = "framework-full-nice-v1"`` (or a
  callable ``validate_full_nice_contract(bundle)`` returning True);
* callable ``build_nice_evaluator(*, bundle, output)`` returning an evaluator
  callable invoked as ``evaluator(request=..., batch=..., model_ref=...,
  main_skills=...)``;
* the evaluator must resolve the *current accepted Full ModelRef* (weights
  checkpoint identity, not adapter), report exact ``batch_id`` and
  ``training_order`` binding, ``comparable=`` / ``skill_scores`` or
  ``batch_surrogate`` values for the frozen skills, explicit
  ``optimizer_step_called=False``/``weights_updated`` false, explicit usage
  (no invented cost) and cache/report identities scoped by model/current
  checkpoint and scoring definition.  It must not rewrite model weights.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from pathlib import Path

FULL_NICE_CONTRACT = "framework-full-nice-v1"
_FORBIDDEN_LORA_MODULES = ("framework_nice_evaluator", "framework_nice_evaluator.py")


class FullNICEContractError(ValueError):
    pass


def _load_module(spec):
    path = Path(str(spec))
    if path.is_file():
        name = "_self_curate_full_nice_" + __import__("hashlib").sha256(
            str(path.resolve()).encode()).hexdigest()[:12]
        if name in sys.modules:
            return sys.modules[name]
        module_spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
        return module
    return importlib.import_module(str(spec))


def validate_full_nice_module(spec, *, bundle=None):
    """Validate a site-provided Full NICE module against the external contract."""
    text = str(spec or "")
    if not text:
        raise FullNICEContractError("Full NICE evaluator module is missing")
    if text.endswith(_FORBIDDEN_LORA_MODULES):
        raise FullNICEContractError(
            "framework_nice_evaluator is LoRA M=1 only and cannot serve Full NICE")
    try:
        module = _load_module(text)
    except Exception as exc:
        raise FullNICEContractError("Full NICE module cannot be imported: " + str(exc)) from exc
    if not callable(getattr(module, "build_nice_evaluator", None)):
        raise FullNICEContractError("Full NICE module lacks build_nice_evaluator")
    marker = getattr(module, "NICE_EVALUATOR_CONTRACT", None)
    validator = getattr(module, "validate_full_nice_contract", None)
    if marker != FULL_NICE_CONTRACT and not callable(validator):
        raise FullNICEContractError(
            "Full NICE module must declare NICE_EVALUATOR_CONTRACT='framework-full-nice-v1' "
            "or provide validate_full_nice_contract(bundle)")
    if callable(validator) and bundle is not None:
        try:
            valid = validator(bundle)
        except Exception as exc:
            raise FullNICEContractError("Full NICE contract validator failed: " + str(exc)) from exc
        if valid is not True:
            raise FullNICEContractError("Full NICE contract validator did not return True")
    return {
        "contract": FULL_NICE_CONTRACT,
        "module": text,
        "build_nice_evaluator": str(inspect.signature(module.build_nice_evaluator)),
    }


def validate_full_nice_result(report, *, batch, model_ref, main_skills=()):
    """Validate one result returned through the Full NICE external contract."""
    if not isinstance(report, dict):
        raise FullNICEContractError("Full NICE evaluator must return an object report")
    batch_id = getattr(batch, "batch_id", None)
    order = list(getattr(batch, "training_order", ()) or ())
    if report.get("batch_id") != batch_id:
        raise FullNICEContractError("Full NICE report does not bind the exact BatchManifest")
    if list(report.get("training_order") or []) != order:
        raise FullNICEContractError("Full NICE report training_order differs from BatchManifest")
    if report.get("optimizer_step_called") is not False:
        raise FullNICEContractError("Full NICE evaluator must report optimizer_step_called=false")
    if report.get("weights_updated") not in (None, False):
        raise FullNICEContractError("Full NICE evaluator modified model weights")
    if report.get("comparable") is False or report.get("status") == "blocked":
        raise FullNICEContractError("Full NICE report is blocked/not comparable")
    if report.get("model_hash") not in (None, getattr(model_ref, "model_hash", None)):
        raise FullNICEContractError("Full NICE report belongs to another model")
    if not isinstance(report.get("usage"), dict):
        raise FullNICEContractError("Full NICE report must expose explicit usage")
    skills = tuple(main_skills or ())
    if skills and report.get("aggregation") == "skill_conditioned_v1":
        if not set(skills) <= set((report.get("skill_scores") or {}).keys()):
            raise FullNICEContractError("Full NICE report misses frozen round skills")
    return report


def wrap_full_nice_evaluator(evaluator, *, batch=None):
    """Wrap a site Full evaluator to enforce result contract and no weight edits."""
    if not callable(evaluator):
        raise FullNICEContractError("Full NICE builder must return a callable evaluator")

    def call(*, request, batch, model_ref, main_skills=None, **kwargs):
        report = evaluator(request=request, batch=batch, model_ref=model_ref,
                           main_skills=main_skills, **kwargs)
        validate_full_nice_result(report, batch=batch, model_ref=model_ref,
                                  main_skills=main_skills or ())
        report = dict(report)
        report.setdefault("full_nice_contract", FULL_NICE_CONTRACT)
        return report

    call.full_nice_contract = FULL_NICE_CONTRACT
    call.inner = evaluator
    return call
