"""Legitimate first-round scoring Adam calibration for the dual4090 profile.

Why this step exists
--------------------
The framework NICE evaluator transforms candidate gradients with an immutable
named Adam state (see ``framework_nice``/``nice_projection``).  The initial
adapter A0 is a fresh PEFT adapter; it has no training optimizer history, and
zero moments or another adapter's moments are forbidden.  This module builds
the missing state from **real backward passes at the fixed accepted A0**:

* the frozen training pool is split exactly like ``framework_prepare``
  (dedup, length admission, dev and benchmark exclusion);
* a deterministic seed-42 subset of admitted training rows is used;
* the real BF16 base + A0 LoRA model runs the frozen assistant-token MEAN-NLL
  loss with BF16 forward, FP32 loss, gradient checkpointing, micro_batch=1 and
  global batch 32;
* after each accumulated batch the read-only Adam first/second moments are
  updated with beta1=0.9, beta2=0.999 and step++ exactly as AdamW would, but
  **the model weights are never stepped or modified**;
* the resulting FP32 named state is published as an immutable
  ``nice-named-adam-v1`` receipt and a ``framework-scoring-adam-asset-v1``
  manifest bound to the canonical accepted A0 ModelRef and adapter bytes.

This is an explicit calibration of moments at the accepted scoring model, not
a warmup checkpoint and not a model update.  It does not change the formal
NICE formulas, data exposure/quotas, adapter bytes or base bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

from .common import atomic_replace, digest, read, sha, write
from .framework_skill_protocol import freeze_training_pool, select_skill_dev

CALIBRATION_SCHEMA = "framework-scoring-adam-calibration-v1"
STATE_SCHEMA = "framework-scoring-adam-state-v1"
DEFAULT_CALIBRATION = {
    "schema": CALIBRATION_SCHEMA,
    "method": "frozen_weight_adam_moment_calibration_v1",
    "epochs": 4,
    "records": 600,
    "global_batch_size": 32,
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 32,
    "max_length": 2048,
    "learning_rate": 5e-6,
    "weight_decay": 0.01,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,
    "loss_reduction": "assistant_token_mean_nll_v1",
    "supervision_policy": "last_assistant_only_v1",
    "seed": 42,
    "base_dtype": "bfloat16",
    "gradient_checkpointing": True,
    "weight_updates_applied": False,
    "optimizer_step_called": False,
}


def _model_meta(config):
    model = config.get("model")
    if isinstance(model, dict):
        return model
    return {}


def _model_key(config):
    return str(config.get("model_key") or "qwen3_4b")


def _revision(config):
    return (_model_meta(config).get("revision")
            or str(config.get("revision") or ""))


def _lora_config(config, *, require_validation=True):
    lora = dict(config.get("lora") or {})
    if require_validation:
        expected = {"rank": 8, "alpha": 16, "dropout": 0.0, "bias": "none",
                    "max_length": 2048, "parameterization": "lora",
                    "base_frozen": True}
        for key, value in expected.items():
            if lora.get(key) != value:
                raise ValueError("Scoring Adam calibration requires frozen LoRA "
                                 "field " + key + "=" + str(value))
    return lora


def _load_lengths(path):
    values = read(path)
    if values.get("schema") != "framework-token-lengths-v1":
        raise ValueError("Scoring Adam needs the frozen framework length receipt")
    identity = values.get("identity")
    body = {k: v for k, v in values.items() if k != "identity"}
    if identity != digest(body) or values.get("missing"):
        raise ValueError("Length receipt identity invalid or incomplete")
    return {str(k): int(v) for k, v in (values.get("lengths") or {}).items()}


def select_calibration_rows(root, config_path, *, pool, lengths, benchmark_ids,
                            preview=None, records=None, seed=42):
    """Deterministically select admitted training rows for moment calibration."""
    config = read(config_path)
    lora = _lora_config(config)
    pool = Path(pool)
    rows = [json.loads(line) for line in
            pool.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Scoring Adam pool is empty")
    length_map = _load_lengths(lengths)
    benchmark = (set(str(line).strip() for line in
                     Path(benchmark_ids).read_text(encoding="utf-8").splitlines()
                     if line.strip()) if benchmark_ids else set())
    preview_path = Path(preview) if preview else Path(root) / "dual4090" / "if-split-preview.json"
    if preview_path.is_file():
        saved = read(preview_path)
        dev = saved.get("dev") or {}
        dev_ids = set(dev.get("unique_ids") or ())
        if dev.get("gaps"):
            raise ValueError("Frozen dev split has gaps: " + str(dev["gaps"]))
        if saved.get("pool_sha256") not in (None, sha(pool)):
            raise ValueError("Scoring Adam preview pool checksum differs")
    else:
        from .common import read as _read
        _ = _read
        skills = list(config.get("skill") or config.get("skills") or (
            "format", "lexical", "length", "case", "language",
            "punctuation", "composition", "required_content", "boundary"))
        dev = select_skill_dev(rows, skills=skills, per_skill=20, seed=42,
                               benchmark_ids=benchmark)
        if dev.get("gaps"):
            raise ValueError("Cannot freeze dev split for calibration: " + str(dev["gaps"]))
        dev_ids = set(dev["unique_ids"])
    if not dev_ids:
        raise ValueError("Calibration needs a frozen nonempty dev split")
    frozen = freeze_training_pool(
        rows, max_length=int(lora["max_length"]), length_by_id=length_map,
        excluded_ids=dev_ids, benchmark_ids=benchmark)
    admitted = set(frozen["admitted_ids"])
    if not admitted:
        raise ValueError("Calibration training pool is empty")
    requested = int(records if records is not None else DEFAULT_CALIBRATION["records"])
    if requested < 1:
        raise ValueError("Calibration record count must be positive")
    ordered = sorted(admitted, key=lambda data_id: digest({
        "schema": CALIBRATION_SCHEMA, "seed": int(seed), "id": data_id}))
    chosen_ids = ordered[:min(requested, len(ordered))]
    if len(chosen_ids) < int(DEFAULT_CALIBRATION["global_batch_size"]) and not (
            requested < int(DEFAULT_CALIBRATION["global_batch_size"])):
        raise ValueError("Not enough admitted rows for one calibration batch")
    by_id = {str(row["id"]): row for row in rows}
    chosen = [by_id[data_id] for data_id in chosen_ids]
    return {
        "schema": CALIBRATION_SCHEMA,
        "rows": chosen, "ids": chosen_ids, "records": len(chosen),
        "pool_sha256": sha(pool), "lengths_identity": read(lengths).get("identity"),
        "dev_identity": dev.get("identity"), "dev_unique_ids": sorted(dev_ids),
        "benchmark_excluded_count": len(benchmark),
        "admitted_count": len(admitted), "quota_identity": frozen.get("quota_identity"),
        "config": {**DEFAULT_CALIBRATION,
                   "epochs": int(config.get("scoring_adam_epochs", 4)),
                   "seed": int(seed),
                   "max_length": int(lora["max_length"])},
    }


def _parameter_hash(model, names):
    import torch
    h = hashlib.sha256()
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name in names:
            value = params[name].detach().float().cpu().contiguous().numpy()
            h.update(name.encode("utf-8"))
            h.update(str(tuple(value.shape)).encode("utf-8"))
            h.update(value.tobytes())
    return h.hexdigest()


def _write_data_file(path, rows):
    path = Path(path)
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True)
                   + "\n" for row in rows).encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Existing calibration data differs: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
        with tmp.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_replace(tmp, path)
    return sha(path)


def run_calibration(plan, *, output_dir, model_path, tokenizer, adapter_path,
                    config_path, device="cuda:0", test_profile=False,
                    allow_cpu_test=False, initial_adapter=None, expected_ref=None):
    """Execute real frozen-weight moment calibration and publish the asset."""
    import torch
    from transformers import AutoTokenizer
    from self_curate.contracts import ModelRef
    from self_curate.preparation.ordinary_tokenization import renderer
    from self_curate.training.artifacts import checkpoint_fingerprint
    from self_curate.training.ordinary import encode_example
    from .framework_adapters import (
        export_scoring_asset, load_scoring_asset, validate_scoring_asset,
    )
    from .nice_optimizer import create as create_receipt

    use_cuda = str(device).startswith("cuda")
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested for scoring Adam calibration "
                           "but torch.cuda is unavailable")
    if not use_cuda and not (test_profile and allow_cpu_test):
        raise RuntimeError("CPU scoring Adam calibration is allowed only for "
                           "explicit local test profiles")
    config = read(config_path)
    rows = list(plan["rows"])
    if not rows:
        raise ValueError("Calibration plan has no rows")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "calibration-data.jsonl"
    data_sha = _write_data_file(data_path, rows)
    tokenizer_obj = AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
    tokenizer_obj.pad_token = tokenizer_obj.pad_token or tokenizer_obj.eos_token
    tokenizer_identity = renderer(tokenizer_obj).identity
    model_path = Path(model_path).resolve()
    adapter_path = Path(adapter_path).resolve()
    base_fp = checkpoint_fingerprint(model_path)[0]
    adapter_fp = checkpoint_fingerprint(adapter_path)[0]
    model_key = _model_key(config)
    revision = _revision(config)
    lora = _lora_config(config)
    model_ref = ModelRef(
        base_model_id=model_key, revision=revision, weights_hash=base_fp,
        tokenizer=tokenizer_identity, parameterization="lora",
        adapter_hash=adapter_fp)

    if expected_ref is not None and model_ref.to_dict() != expected_ref:
        raise ValueError("Calibration worker model differs from accepted ModelRef")
    # Keep the calibration schedule explicit and frozen.
    calibration = dict(DEFAULT_CALIBRATION)
    calibration["epochs"] = int(plan["config"].get("epochs", 4))
    calibration["seed"] = int(plan["config"].get("seed", 42))
    calibration["max_length"] = int(plan["config"].get("max_length", 2048))
    calibration["records"] = len(rows)
    calibration["base_dtype"] = "bfloat16" if use_cuda else "float32"
    calibration_body = {
        **calibration,
        "model_ref": model_ref.to_dict(),
        "base_fingerprint": base_fp,
        "adapter_fingerprint": adapter_fp,
        "tokenizer_identity": tokenizer_identity.to_dict()
        if hasattr(tokenizer_identity, "to_dict") else str(tokenizer_identity),
        "lora": lora,
        "selection": {
            "pool_sha256": plan.get("pool_sha256"),
            "admitted_count": plan.get("admitted_count"),
            "ids_sha256": digest(plan.get("ids") or []),
            "dev_identity": plan.get("dev_identity"),
            "benchmark_excluded_count": plan.get("benchmark_excluded_count"),
        },
    }
    config_hash = digest(calibration_body)

    from .framework_nice import load_readonly_adam  # noqa: F401  (schema check later)
    from self_curate.training.peft_store import LoRASettings, PeftModelStore

    settings = LoRASettings.from_dict(lora)
    from dataclasses import replace
    initial_path = Path(initial_adapter).resolve() if initial_adapter else adapter_path
    initial_model = replace(model_ref, adapter_hash=checkpoint_fingerprint(initial_path)[0])
    store = PeftModelStore(
        base_path=model_path, initial_model=initial_model,
        initial_adapter=initial_path, settings=settings,
        dtype="bfloat16" if use_cuda else "float32",
        loader="AutoModelForCausalLM", base_fingerprint=base_fp)
    if model_ref != initial_model:
        store.register_reference({"identity": model_ref.model_hash, "adapter": str(adapter_path),
                                  "adapter_hash": adapter_fp})
    loaded = store.load_reference(model_ref)
    model = loaded.model
    model.to(device)
    trainable = sorted(name for name, p in model.named_parameters()
                       if p.requires_grad)
    if not trainable:
        raise ValueError("Calibration model has no trainable LoRA parameters")
    params = dict(model.named_parameters())
    weights_before = _parameter_hash(model, trainable)
    base_before = checkpoint_fingerprint(model_path)[0]

    from self_curate.training.ordinary import encode_example as _encode
    encoded = []
    for row in rows:
        value = _encode(row, tokenizer_obj, int(calibration["max_length"]),
                        last_assistant_only=True)
        ids = list(value["input_ids"])
        labels = list(value["labels"])
        supervised = sum(1 for v in labels[1:] if v != -100)
        if not ids or len(ids) > int(calibration["max_length"]) or supervised < 1:
            raise ValueError("Calibration row failed frozen length/supervision")
        encoded.append((ids, labels, supervised))

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(int(calibration["seed"]))
    if use_cuda:
        torch.cuda.manual_seed_all(int(calibration["seed"]))
        torch.cuda.reset_peak_memory_stats()
    beta1 = float(calibration["adam_beta1"])
    beta2 = float(calibration["adam_beta2"])
    exp_avg = {name: torch.zeros_like(params[name], dtype=torch.float32, device=device)
               for name in trainable}
    exp_avg_sq = {name: torch.zeros_like(params[name], dtype=torch.float32, device=device)
                  for name in trainable}
    global_batch = int(calibration["global_batch_size"])
    epochs = int(calibration["epochs"])
    step = 0
    total_forward_samples = 0
    started = time.monotonic()
    model.train()
    if settings.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    # Sorted deterministic order per epoch, independent of hash randomization.
    order = sorted(range(len(encoded)), key=lambda i: digest({
        "schema": CALIBRATION_SCHEMA, "seed": int(calibration["seed"]),
        "index": i, "id": rows[i]["id"]}))
    for epoch in range(epochs):
        epoch_order = sorted(order, key=lambda i: digest({
            "schema": CALIBRATION_SCHEMA, "seed": int(calibration["seed"]),
            "epoch": epoch, "index": i, "id": rows[i]["id"]}))
        for start in range(0, len(epoch_order), global_batch):
            if start == 0 or start % (global_batch * 5) == 0:
                print(f"[scoring-adam] epoch={epoch+1}/{epochs} rows={start}/{len(epoch_order)}", flush=True)
            batch_indices = epoch_order[start:start + global_batch]
            batch_size = len(batch_indices)
            model.zero_grad(set_to_none=True)
            for index in batch_indices:
                ids, labels, supervised = encoded[index]
                ids_t = torch.tensor([ids], dtype=torch.long, device=device)
                labels_t = torch.tensor([labels], dtype=torch.long, device=device)
                mask = torch.ones_like(ids_t)
                try:
                    loss_sum = model.self_curate_loss_sum(ids_t, mask, labels_t)
                    loss = loss_sum / float(supervised) / float(batch_size)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite calibration loss")
                    loss.backward()
                finally:
                    del ids_t, labels_t, mask
                total_forward_samples += 1
            for name in trainable:
                parameter = params[name]
                gradient = (parameter.grad.detach().float()
                            if parameter.grad is not None
                            else torch.zeros_like(parameter, dtype=torch.float32))
                if not torch.isfinite(gradient).all():
                    raise ValueError("Nonfinite calibration gradient: " + name)
                exp_avg[name].mul_(beta1).add_(gradient, alpha=1.0 - beta1)
                exp_avg_sq[name].mul_(beta2).addcmul_(
                    gradient, gradient, value=1.0 - beta2)
            step += 1
            model.zero_grad(set_to_none=True)
        if use_cuda:
            torch.cuda.synchronize()
    wall_seconds = time.monotonic() - started
    weights_after = _parameter_hash(model, trainable)
    base_after = checkpoint_fingerprint(model_path)[0]
    adapter_after_disk = checkpoint_fingerprint(adapter_path)[0]
    if weights_after != weights_before:
        raise ValueError("Scoring Adam calibration changed model weights")
    if base_after != base_before or base_after != base_fp:
        raise ValueError("Scoring Adam calibration modified frozen base bytes")
    if adapter_after_disk != adapter_fp:
        raise ValueError("Scoring Adam calibration modified initial adapter bytes")

    state_tensors = {
        name: {"exp_avg": exp_avg[name].detach().float().cpu().clone(),
               "exp_avg_sq": exp_avg_sq[name].detach().float().cpu().clone(),
               "step": int(step)}
        for name in trainable
    }
    state_path = output_dir / "scoring-adam-state.pt"
    tmp = state_path.with_name(state_path.name + "." + str(os.getpid()) + ".tmp")
    torch.save({
        "schema": STATE_SCHEMA,
        "state": state_tensors,
        "model_identity": model_ref.model_hash,
        "adapter_hash": adapter_fp,
        "base_fingerprint": base_fp,
        "warmup_data_sha256": data_sha,
        "warmup_config_hash": config_hash,
    }, tmp)
    os.replace(tmp, state_path)
    receipt = create_receipt(str(state_path), model_ref.model_hash, data_sha,
                             config_hash)
    asset_path = output_dir / "asset.json"
    # Never overwrite a different already-published asset.
    if asset_path.exists():
        existing = validate_scoring_asset(
            read(asset_path), expected_model_ref=model_ref,
            expected_adapter_hash=adapter_fp)
        # A concurrent/duplicate run must reproduce exactly the same identity.
        if existing.get("asset_identity") != export_scoring_asset(
                receipt=receipt, model_identity=model_ref.model_hash,
                adapter_hash=adapter_fp, output=output_dir / ".asset-check.json",
                parameter_order=tuple(trainable))["asset_identity"]:
            raise ValueError("Existing scoring asset differs from calibration")
        Path(output_dir / ".asset-check.json").unlink(missing_ok=True)
        Path(output_dir / ".asset-check-receipt.json").unlink(missing_ok=True)
        asset = existing
    else:
        asset = export_scoring_asset(
            receipt=receipt, model_identity=model_ref.model_hash,
            adapter_hash=adapter_fp, output=asset_path,
            parameter_order=tuple(trainable))
    load_scoring_asset(asset_path, expected_model_ref=model_ref,
                       expected_adapter_hash=adapter_fp)
    torch_peaks = None
    if use_cuda:
        torch_peaks = {
            "allocated_peak_bytes": int(torch.cuda.max_memory_allocated()),
            "reserved_peak_bytes": int(torch.cuda.max_memory_reserved()),
        }
    result = {
        "schema": "framework-scoring-adam-calibration-result-v1",
        "status": "completed",
        "output_dir": str(output_dir.resolve()),
        "state_path": str(state_path.resolve()),
        "asset_path": str(asset_path.resolve()),
        "asset_identity": asset.get("asset_identity"),
        "receipt": receipt,
        "model_ref": model_ref.to_dict(),
        "model_hash": model_ref.model_hash,
        "adapter_hash": adapter_fp,
        "base_fingerprint": base_fp,
        "tokenizer_identity": calibration_body["tokenizer_identity"],
        "data_path": str(data_path.resolve()),
        "data_sha256": data_sha,
        "config_hash": config_hash,
        "calibration": calibration,
        "calibration_body": calibration_body,
        "step": int(step),
        "epochs": epochs,
        "records": len(rows),
        "samples_seen": total_forward_samples,
        "wall_seconds": wall_seconds,
        "device": str(device),
        "test_profile": bool(test_profile),
        "weights_unchanged": True,
        "weights_before_hash": weights_before,
        "weights_after_hash": weights_after,
        "base_unchanged": True,
        "adapter_disk_unchanged": True,
        "weight_updates_applied": False,
        "optimizer_step_called": False,
        "torch_peaks": torch_peaks,
        "monetary_cost": None,
        "monetary_cost_status": "missing",
    }
    write(output_dir / "calibration.json", result)
    return result


def worker_main(job_path):
    """Entry point for the explicit single-GPU calibration child process."""
    job = read(job_path)
    expected = job.get("expected_gpu_uuid")
    if expected:
        from .device_env import assert_single_gpu_child, sanitize_ray_env_inplace
        sanitize_ray_env_inplace(tmpdir=Path(job["output_dir"]) / "ray-tmp")
        assert_single_gpu_child(expected)
        if (job.get("test_profile") and job.get("allow_cpu_test")
                and job.get("test_device") == "cpu"):
            device = "cpu"
        else:
            device = "cuda:0"
    else:
        if not (job.get("test_profile") and job.get("allow_cpu_test")):
            raise ValueError("Scoring Adam worker needs an explicit expected GPU UUID")
        device = "cpu"
    result = run_calibration(
        job["plan"], output_dir=job["output_dir"],
        model_path=job["model_path"], tokenizer=job["tokenizer"],
        adapter_path=job["adapter_path"], config_path=job["config_path"],
        initial_adapter=job.get("initial_adapter"), expected_ref=job.get("expected_ref"),
        device=device, test_profile=bool(job.get("test_profile")),
        allow_cpu_test=bool(job.get("allow_cpu_test")))
    worker_result = dict(result)
    worker_result.update({
        "worker_pid": os.getpid(),
        "expected_gpu_uuid": expected,
        "actual_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "environment_keys": sorted(os.environ),
        "worker_entry": "framework_scoring_adam.worker_main",
        "worker_job_schema": job.get("schema"),
    })
    write(Path(job["result_path"]), worker_result)
    print(json.dumps({"status": "completed",
                      "asset_path": result["asset_path"],
                      "step": result["step"],
                      "model_hash": result["model_hash"]}, ensure_ascii=False))
    return 0


def run_calibration_job_worker(payload):
    """Managed-stage wrapper: reuse worker_main in an isolated child."""
    job_path = Path(payload["job_path"])
    result_path = Path(payload["result_file"])
    worker_main(job_path)
    result = read(result_path)
    return {
        "worker_pid": result.get("worker_pid", os.getpid()),
        "expected_gpu_uuid": result.get("expected_gpu_uuid"),
        "actual_cuda_visible_devices": result.get("actual_cuda_visible_devices",
                                                  os.environ.get("CUDA_VISIBLE_DEVICES")),
        "environment_keys": result.get("environment_keys", sorted(os.environ)),
        "device": result.get("device"),
        "worker_entry": "framework_scoring_adam.run_calibration_job_worker",
        "asset_identity": result.get("asset_identity"),
        "model_hash": result.get("model_hash"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    return worker_main(args.job)


if __name__ == "__main__":
    raise SystemExit(main())
