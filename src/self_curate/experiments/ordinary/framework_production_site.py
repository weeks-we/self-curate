"""Production framework site adapters.

The execution site supplies model/tokenizer/checker/NICE assets and endpoints.
This module owns the framework-specific wiring; it never downloads weights and
never falls back to a tiny fixture.  Missing checker/NICE assets raise an
explicit error instead of inventing scores.
"""
from __future__ import annotations

import importlib
import json
import os
import time
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, sha, write
from self_curate.experiments.ordinary.framework_adapters import RefreshAdapter


def _env(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError("Missing production asset/env: " + name)
    return value


def _module(path):
    return importlib.import_module(path)


def generate(model_ref, tasks, *, output, resume):
    """Generate development answers through the pinned OpenAI-compatible API."""
    from openai import OpenAI
    endpoint = _env("FRAMEWORK_DEV_ENDPOINT")
    model_id = _env("FRAMEWORK_DEV_MODEL_ID")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=endpoint, api_key=os.environ.get("VLLM_API_KEY", "local"),
                    max_retries=0, timeout=300)
    identity = digest({"model": model_ref.model_hash if hasattr(model_ref, "model_hash")
                       else model_ref, "tasks": [task["id"] for task in tasks],
                       "endpoint": endpoint, "model_id": model_id})
    cache = output / "generation.json"
    values = read(cache) if cache.is_file() else {"identity": identity, "answers": {}}
    if values.get("identity") != identity:
        raise ValueError("Development generation identity changed")
    answers = []
    started = time.monotonic()
    for task in tasks:
        key = task["id"]
        if key in values["answers"]:
            answers.append(values["answers"][key])
            continue
        messages = list(task.get("messages") or [])
        if not messages:
            messages = [{"role": "user", "content": task["instruction"]}]
        response = client.chat.completions.create(
            model=model_id, messages=messages, temperature=0, max_tokens=2048)
        answer = response.choices[0].message.content or ""
        values["answers"][key] = answer
        write(cache, values)
        answers.append(answer)
    return {"answers": answers,
            "usage": {"compute": {"wall_seconds": time.monotonic() - started,
                                  "processed_tokens": len(tasks)},
                      "scoring_tokens": len(tasks)}}


def check(task, answer):
    """Delegate to the pinned official/rule checker asset, never a fallback."""
    module = _module(_env("FRAMEWORK_IF_CHECKER_MODULE"))
    if not hasattr(module, "check"):
        raise RuntimeError("IF checker asset must expose check(task, answer)")
    value = module.check(task, answer)
    if not isinstance(value, dict) or not isinstance(value.get("passed"), bool):
        raise ValueError("IF checker must return {passed: bool, ...}")
    return value


def _store(bundle, output):
    from transformers import AutoTokenizer
    from self_curate.contracts import ModelRef
    from self_curate.preparation.ordinary_tokenization import renderer
    from self_curate.training.artifacts import checkpoint_fingerprint
    tokenizer = AutoTokenizer.from_pretrained(bundle["tokenizer"],
                                              local_files_only=True)
    base = Path(bundle["model_path"])
    base_hash = checkpoint_fingerprint(base)[0]
    model_ref = ModelRef(
        base_model_id=bundle.get("model_id", bundle["config"]["model"]),
        revision=bundle["revision"], weights_hash=base_hash,
        tokenizer=renderer(tokenizer).identity,
        parameterization=bundle["parameterization"],
        adapter_hash=bundle.get("initial_adapter_hash"))
    if bundle["parameterization"] == "lora":
        from self_curate.training.peft_store import LoRASettings, PeftModelStore
        store = PeftModelStore(
            base_path=base, initial_model=model_ref,
            initial_adapter=bundle["initial_adapter"],
            settings=LoRASettings.from_dict(bundle["lora"]),
            dtype=bundle.get("dtype", "bfloat16"), loader="AutoModelForCausalLM",
            base_fingerprint=base_hash)
    else:
        from self_curate.experiments.ordinary.exp002_entry import HFModelStore
        store = HFModelStore({base_hash: str(base)},
                             device=bundle.get("device", "cuda"),
                             dtype=bundle.get("dtype", "bfloat16"))
    return store, model_ref


def build_refresh(*, bundle, records, output):
    from self_curate.signals.refresh import FocusedRefreshService
    from self_curate.signals.service import SignalService
    from self_curate.signals.torch_backend import TorchSignalBackend
    from self_curate.data.outer_usage import OuterExposureHistory
    store, model_ref = _store(bundle, output)
    skills = tuple(bundle["skill_catalog"])

    def factory(current):
        return FocusedRefreshService(
            SignalService(model=current,
                          backend=TorchSignalBackend(store, backend="real",
                                                     device=bundle.get("device", "cuda")),
                          output=Path(output) / "signals" / current.model_hash),
            branch_id=bundle.get("branch_id", "framework"),
            known_skills=skills,
            output=Path(output) / "refresh" / current.model_hash,
            max_refresh_records=int(bundle.get("max_refresh_records", 4096)),
            max_context_tokens=int(bundle.get("context_tokens_max", 32768)))
    history = OuterExposureHistory(branch_id=bundle.get("branch_id", "framework"),
                                   backend="real")
    return RefreshAdapter(service_factory=factory, records=records, skills=skills,
                          history=history, branch_id=bundle.get("branch_id", "framework"),
                          backend="real")


def build_nice_evaluator(*, bundle, output):
    """Delegate to the pinned NICE asset; raise instead of fabricating scores."""
    module_name = bundle.get("nice_evaluator_module")
    if not module_name or module_name == __name__:
        module_name = os.environ.get("FRAMEWORK_NICE_MODULE")
    if not module_name or module_name == __name__:
        raise RuntimeError("Missing production NICE asset: set nice_evaluator_module "
                           "or FRAMEWORK_NICE_MODULE; no synthetic fallback")
    module = _module(module_name)
    if not hasattr(module, "build_nice_evaluator"):
        raise RuntimeError("NICE asset must expose build_nice_evaluator")
    return module.build_nice_evaluator(bundle=bundle, output=Path(output))
