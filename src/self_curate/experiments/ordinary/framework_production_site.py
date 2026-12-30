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


def generate(model_ref, tasks, *, output, resume, endpoint=None, model_id=None):
    """Generate development answers through the pinned OpenAI-compatible API.

    ``endpoint``/``model_id`` are explicit optional routing for split-GPU
    profiles; when omitted the historic env routing remains for compatibility.
    """
    from openai import OpenAI
    endpoint = endpoint or _env("FRAMEWORK_DEV_ENDPOINT")
    model_id = model_id or _env("FRAMEWORK_DEV_MODEL_ID")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=endpoint, api_key=os.environ.get("VLLM_API_KEY", "local"),
                    max_retries=0, timeout=300)
    identity = digest({"model": model_ref.model_hash if hasattr(model_ref, "model_hash")
                       else model_ref, "tasks": [digest(task) for task in tasks],
                       "endpoint": endpoint, "model_id": model_id})
    cache = output / "generation.json"
    values = read(cache) if cache.is_file() else {"identity": identity, "answers": {}}
    if values.get("identity") != identity:
        raise ValueError("Development generation identity changed")
    answers = []
    started = time.monotonic()
    from self_curate.experiments.ordinary.observability import progress as _progress
    skipped = sum(1 for task in tasks if task["id"] in values["answers"])
    progress_task = _progress("dev 逐题生成", len(tasks), unit="题", skipped=skipped)
    try:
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
            progress_task.advance()
    except BaseException:
        progress_task.finish("failed")
        raise
    progress_task.finish("completed")
    return {"answers": answers,
            "usage": {"compute": {"wall_seconds": time.monotonic() - started,
                                  "processed_tokens": len(tasks)},
                      "scoring_tokens": len(tasks)}}


def check(task, answer):
    """Delegate to the pinned official/rule checker asset, never a fallback."""
    module_name = (os.environ.get("FRAMEWORK_IF_CHECKER_MODULE")
                   or "self_curate.experiments.ordinary.framework_if_checker")
    module = _module(module_name)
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


def _refresh_limits(bundle, records):
    if (bundle.get("profile") != "framework_lora_dual4090"
            and bundle.get("protocol") != "skill_conditioned_v1"):
        return (int(bundle.get("max_refresh_records", 4096)),
                int(bundle.get("context_tokens_max", 32768)))
    # The scorer sums whole records across the pool. Agent context is per request.
    rows = len(records)
    tokens = sum(record.stats.context_tokens for record in records)
    return (min(rows, int(bundle.get("max_refresh_records", rows))),
            min(tokens, int(bundle.get("max_refresh_context_tokens", tokens))))


def build_refresh(*, bundle, records, output, store=None):
    from self_curate.signals.refresh import FocusedRefreshService
    from self_curate.signals.service import SignalService
    from self_curate.signals.torch_backend import TorchSignalBackend
    from self_curate.data.outer_usage import OuterExposureHistory
    if store is None:
        store, model_ref = _store(bundle, output)
    skills = tuple(bundle["skill_catalog"])
    records = tuple(records)
    row_limit, token_limit = _refresh_limits(bundle, records)

    def factory(current):
        frozen = (bundle.get("profile") == "framework_lora_dual4090"
                  or bundle.get("protocol") == "skill_conditioned_v1")
        if frozen:
            print(f"[refresh] pool={len(records)} max_refresh_records={row_limit} "
                  f"max_refresh_context_tokens={token_limit}", flush=True)
        return FocusedRefreshService(
            SignalService(model=current,
                          backend=TorchSignalBackend(store, backend="real",
                                                     reuse_frozen_batch=frozen,
                                                     device=bundle.get("device", "cuda")),
                          output=Path(output) / "signals" / current.model_hash),
            branch_id=bundle.get("branch_id", "framework"),
            known_skills=skills,
            output=Path(output) / "refresh" / current.model_hash,
            max_refresh_records=row_limit, max_context_tokens=token_limit)
    history = OuterExposureHistory(branch_id=bundle.get("branch_id", "framework"),
                                   backend="real")
    return RefreshAdapter(service_factory=factory, records=records, skills=skills,
                          history=history, branch_id=bundle.get("branch_id", "framework"),
                          backend="real")


def build_nice_evaluator(*, bundle, output):
    """Delegate to the pinned NICE asset; raise instead of fabricating scores."""
    module_name = bundle.get("nice_evaluator_module")
    full = bundle.get("parameterization") == "full"
    if full:
        if not module_name or module_name == __name__:
            module_name = os.environ.get("FRAMEWORK_NICE_MODULE")
        if not module_name or module_name == __name__:
            raise RuntimeError(
                "Full NICE requires a site-provided Full evaluator module; the "
                "built-in framework_nice_evaluator is LoRA M=1 only")
        from .framework_full_contract import (
            validate_full_nice_module, wrap_full_nice_evaluator,
        )
        validate_full_nice_module(str(module_name), bundle=bundle)
        module = _module(str(module_name))
        evaluator = module.build_nice_evaluator(bundle=bundle, output=Path(output))
        return wrap_full_nice_evaluator(evaluator)
    if not module_name or module_name == __name__:
        module_name = (os.environ.get("FRAMEWORK_NICE_MODULE")
                       or "self_curate.experiments.ordinary.framework_nice_evaluator")
    if not module_name or module_name == __name__:
        raise RuntimeError("Missing production NICE module: set "
                           "nice_evaluator_module or FRAMEWORK_NICE_MODULE; "
                           "no synthetic fallback")
    module = _module(module_name)
    if not hasattr(module, "build_nice_evaluator"):
        raise RuntimeError("NICE asset must expose build_nice_evaluator")
    return module.build_nice_evaluator(bundle=bundle, output=Path(output))
