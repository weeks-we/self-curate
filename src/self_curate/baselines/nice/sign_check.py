"""Actual NICE development-gradient sign check and receipt production.

This is not a string flag.  The checker reloads every warmup checkpoint, rebuilds
each development task's ``reward * sum_t -log p`` gradient, projects it with the
declared projector, and compares the result with the stored development matrix.
It also recomputes the opposite ``+log p`` convention and requires it to point
the other way, so a systematic sign flip cannot pass.

Only a real-asset check can produce a formal receipt.  The local tiny-model run
writes ``synthetic: true`` and the production feature consumer rejects it.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

import numpy as np

from ..common import digest, read_json, sha256_file, write_json
from ..errors import BaselineError, Codes
from ..less.collector import checkpoint_digest
from ..less.projection import make_projector
from .reward_gradient import kept_weights, reward_diagnostics


SCHEMA = "nice-sign-check-receipt-v1"
IMPLEMENTATION = "self_curate.baselines.nice.sign_check"
SIGN_FIELDS = ("sign_check", "sign_check_receipt", "sign_check_receipt_sha256",
               "sign_check_features_id", "features_id")


def manifest_identity(manifest):
    """Non-circular identity of the feature body, independent of the receipt fields."""
    return digest({k: v for k, v in manifest.items() if k not in SIGN_FIELDS})


def _source_hash():
    return sha256_file(Path(__file__))


def _row_for(manifest, checkpoint, group, sample_id, checkpoint_hash):
    from ..feature_manifest import _load_entry

    entry = manifest["dev"][checkpoint][group]
    matrix, ids = _load_entry(
        entry,
        None,
        identity_hash=manifest["identity_hash"],
        checkpoint=checkpoint,
        checkpoint_hash=checkpoint_hash,
        role="dev",
        group=group,
    )
    if sample_id not in ids:
        raise BaselineError(Codes.STALE_CACHE, "Development task is missing from the stored feature rows", sample_id=sample_id)
    return matrix[ids.index(sample_id)]


def _task_gradient(task, *, model, parameters, sketch, device, policy, do_normalize, worst_case_protect, tor, sign=1.0):
    """Return projected reward-weighted sequence gradient for one dev task.

    Mirrors ``nice.collector.collect_target_features``: gradients are
    accumulated *before* projection, weights include the exact supervised token
    count when ``do_normalize=False``, rejection divides by the number of kept
    rollouts, and only then is the accumulated vector projected and
    row-normalized.  Projecting/normalizing each rollout separately changed the
    weighted sum whenever rollout gradient norms differed.
    """
    prompt_ids = list(task["prompt_ids"])
    if not prompt_ids:
        raise BaselineError(Codes.INVALID_SCORE, "NICE development task needs a nonempty prompt")
    rollouts = list(task["rollouts"])
    if not rollouts:
        raise BaselineError(Codes.INVALID_SCORE, "NICE development task has no rollouts")
    rewards = [float(r["reward"]) for r in rollouts]

    def supervised_count(ids):
        if not isinstance(ids, list) or not ids:
            raise BaselineError(Codes.INVALID_SCORE, "Development rollout has no generated tokens")
        return len(ids) - (1 if not prompt_ids else 0)

    counts = [supervised_count(r["ids"]) for r in rollouts]
    kept, info = kept_weights(
        rewards,
        float(task["reference"]["reward"]),
        policy=policy,
        tokens=counts,
        do_normalize=do_normalize,
        worst_case_protect=worst_case_protect,
    )
    accumulator = None
    lengths = []

    def encode(ids):
        labels = [-100] * len(prompt_ids) + list(ids)
        return {
            "input_ids": tor.tensor([prompt_ids + list(ids)], dtype=tor.long, device=device),
            "labels": tor.tensor([labels], dtype=tor.long, device=device),
            "attention_mask": tor.ones((1, len(prompt_ids) + len(ids)), dtype=tor.long, device=device),
        }

    def mean_nll(ids):
        batch = encode(ids)
        outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        logits = outputs.logits[:, :-1, :].float()
        target = batch["labels"][:, 1:]
        loss = tor.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )
        supervised = int((target != -100).sum().item())
        if supervised < 1:
            raise BaselineError(Codes.INVALID_SCORE, "Development rollout has no generated tokens")
        return loss, supervised

    def add(ids, weight, expected_tokens):
        nonlocal accumulator
        loss, supervised = mean_nll(ids)
        if supervised != expected_tokens:
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Sign-check supervised token count differs from the rollout token count",
                expected=expected_tokens,
                actual=supervised,
            )
        grads = tor.autograd.grad(loss, [p for _, p in parameters], allow_unused=True, retain_graph=False)
        flat = tor.cat([
            (g if g is not None else tor.zeros_like(p)).reshape(-1)
            for (_, p), g in zip(parameters, grads)
        ]).float()
        # sign=+1 is grad(-log p) of the mean NLL; weight already carries
        # reward * supervised tokens / rejection denominator (or mean-loss
        # weight when do_normalize=True), exactly as in the collector.
        contribution = sign * float(weight) * flat
        accumulator = contribution if accumulator is None else accumulator + contribution
        lengths.append(supervised)

    if kept:
        for index, weight in kept:
            add(rollouts[index]["ids"], float(weight), counts[index])
    elif info["fallback"]:
        reference_ids = task["reference"]["ids"]
        reference_count = supervised_count(reference_ids)
        scale = 1.0 if do_normalize else float(reference_count)
        add(reference_ids, float(task["reference"]["reward"]) * scale, reference_count)
    dimension = sketch.dimension
    if accumulator is None:
        accumulator = tor.zeros(dimension, dtype=tor.float32, device=device)
    projected = sketch.project(accumulator)
    norm = tor.linalg.vector_norm(projected.float())
    if norm > 0:
        projected = projected / norm
    return projected.detach().float().cpu().numpy(), {
        "lengths": lengths,
        "kept": len(kept),
        "fallback": bool(info["fallback"]),
        "rewards": rewards,
        "reference_reward": float(task["reference"]["reward"]),
    }


def run_sign_check(
    *,
    manifest_path,
    tasks,
    checkpoints,
    checkpoint_hashes,
    model_for,
    parameters_for,
    sketch,
    output,
    backend="real",
    policy="vanilla",
    do_normalize=False,
    worst_case_protect=True,
    device="cpu",
    task_file=None,
    synthetic=None,
    tasks_by_checkpoint=None,
):
    """Recompute and verify every dev feature; write one immutable receipt."""
    import torch as tor

    manifest_path = Path(manifest_path)
    manifest = read_json(manifest_path)
    if manifest.get("schema") != "baseline-features-manifest-v2" or manifest.get("method") != "nice":
        raise BaselineError(Codes.INVALID_CONFIG, "Sign check needs the packaged NICE v2 manifest")
    if list(manifest.get("checkpoints") or []) != list(checkpoints):
        raise BaselineError(Codes.STALE_CACHE, "Sign-check checkpoint order differs from the manifest")
    if backend not in ("mock", "real"):
        raise BaselineError(Codes.INVALID_CONFIG, "Sign-check backend must be explicit mock or real")
    if synthetic is None:
        synthetic = backend != "real"
    if backend == "real" and synthetic:
        raise BaselineError(Codes.INVALID_CONFIG, "A real-asset sign check cannot be declared synthetic")
    if len(set(checkpoints)) != len(checkpoints):
        raise BaselineError(Codes.INVALID_CONFIG, "Duplicate sign-check checkpoint")
    if len(checkpoints) != len(checkpoint_hashes):
        raise BaselineError(Codes.INVALID_CONFIG, "Sign-check checkpoint hashes are incomplete")
    checkpoint_paths = manifest.get("checkpoint_paths") or {}
    if set(checkpoint_paths) != set(checkpoints):
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Manifest checkpoint paths are incomplete")
    for name, expected in checkpoint_hashes.items():
        if checkpoint_digest(checkpoint_paths[name]) != expected:
            raise BaselineError(Codes.STALE_CACHE, "Checkpoint content changed since the manifest", checkpoint=name)

    def task_rows_for(rows):
        return [{
            "sample_id": task["sample_id"],
            "group": task.get("group") or "all",
            "prompt_sha256": digest(task["prompt_ids"]),
            "rollout_sha256": digest(task["rollouts"]),
            "reference_sha256": digest(task["reference"]),
        } for task in rows]

    if tasks_by_checkpoint is not None:
        if set(tasks_by_checkpoint) != set(checkpoints):
            raise BaselineError(Codes.INVALID_CONFIG, "Per-checkpoint task sets are incomplete")
        expected_by_checkpoint = manifest.get("dev_tasks_by_checkpoint") or {}
        if set(expected_by_checkpoint) != set(checkpoints):
            raise BaselineError(Codes.STALE_CACHE, "Manifest lacks per-checkpoint development task identities")
        for checkpoint in checkpoints:
            if expected_by_checkpoint[checkpoint].get("rows") != task_rows_for(tasks_by_checkpoint[checkpoint]):
                raise BaselineError(Codes.STALE_CACHE, "Per-checkpoint sign-check tasks differ from the manifest", checkpoint=checkpoint)
        task_rows = task_rows_for(tasks_by_checkpoint[checkpoints[0]])
    else:
        task_rows = task_rows_for(tasks)
        expected_tasks = manifest.get("dev_tasks") or {}
        if expected_tasks and expected_tasks.get("rows") != task_rows:
            raise BaselineError(Codes.STALE_CACHE, "Sign-check tasks differ from the manifest's frozen development tasks")
    if task_file:
        if sha256_file(task_file) != manifest.get("task_file_sha256") and manifest.get("task_file_sha256"):
            raise BaselineError(Codes.STALE_CACHE, "Sign-check task file changed")

    errors = []
    cosines = []
    lengths = set()
    checked = 0
    sign_failures = []
    norm_failures = []
    for checkpoint in checkpoints:
        checkpoint_hash = checkpoint_hashes[checkpoint]
        model = model_for(checkpoint)
        parameters = parameters_for(checkpoint)
        checkpoint_tasks = (tasks_by_checkpoint[checkpoint] if tasks_by_checkpoint is not None else tasks)
        for task in checkpoint_tasks:
            group = task.get("group") or "all"
            stored = _row_for(manifest, Path(checkpoint).name, group, task["sample_id"], checkpoint_hash)
            recomputed, info = _task_gradient(
                task, model=model, parameters=parameters, sketch=sketch, device=device,
                policy=policy, do_normalize=do_normalize,
                worst_case_protect=worst_case_protect, tor=tor,
            )
            opposite, _ = _task_gradient(
                task, model=model, parameters=parameters, sketch=sketch, device=device,
                policy=policy, do_normalize=do_normalize,
                worst_case_protect=worst_case_protect, tor=tor, sign=-1.0,
            )
            diff = float(np.max(np.abs(stored.astype(np.float64) - recomputed.astype(np.float64))))
            errors.append(diff)
            denom = float(np.linalg.norm(stored) * np.linalg.norm(recomputed))
            cosine = float(np.dot(stored, recomputed) / denom) if denom > 0 else 1.0
            cosines.append(cosine)
            if denom > 0:
                opposite_dot = float(np.dot(stored, opposite))
                if opposite_dot >= 0:
                    sign_failures.append({"checkpoint": Path(checkpoint).name, "sample_id": task["sample_id"], "opposite_dot": opposite_dot})
            lengths.update(info["lengths"])
            checked += 1
    max_abs = max(errors) if errors else None
    max_cos = max(cosines) if cosines else None
    if max_abs is None or max_abs > 1e-4:
        raise BaselineError(Codes.INVALID_SCORE, "Sign-check recomputation differs from the stored features", max_abs_error=max_abs)
    if max_cos is None or max_cos < 1.0 - 1e-4:
        raise BaselineError(Codes.INVALID_SCORE, "Sign-check cosine is below the exact-recompute threshold", max_cosine_error=max_cos)
    if sign_failures:
        raise BaselineError(Codes.INVALID_SCORE, "Sign convention is not distinguishable from +log p", failures=sign_failures[:5])

    expected_normalization = manifest.get("normalization") or (manifest.get("meta") or {}).get("normalization")
    if expected_normalization in ("row_l2", "normalized"):
        for checkpoint in checkpoints:
            checkpoint_hash = checkpoint_hashes[checkpoint]
            for task in (tasks_by_checkpoint[checkpoint] if tasks_by_checkpoint is not None else tasks):
                stored = _row_for(manifest, Path(checkpoint).name, task.get("group") or "all", task["sample_id"], checkpoint_hash)
                norm = float(np.linalg.norm(stored))
                if abs(norm - 1.0) > 1e-4:
                    norm_failures.append({"sample_id": task["sample_id"], "norm": norm})
        if norm_failures:
            raise BaselineError(Codes.INVALID_SCORE, "Stored development features are not row-L2 normalized", failures=norm_failures[:5])

    if len(lengths) < 2:
        raise BaselineError(Codes.INVALID_SCORE, "Sign check needs development rollouts of different lengths", lengths=sorted(lengths))

    weights = manifest.get("weights")
    rates = manifest.get("average_learning_rates")
    if manifest.get("weight_rule") == "epoch_average_lr":
        if not rates or len(rates) != len(checkpoints):
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Checkpoint aggregation lacks epoch-average LRs")
        resolved = [float(v) / sum(float(x) for x in rates) for v in rates]
    else:
        if not weights or len(weights) != len(checkpoints):
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Checkpoint aggregation lacks explicit weights")
        resolved = [float(v) / sum(float(x) for x in weights) for v in weights]
    if abs(sum(resolved) - 1.0) > 1e-9 or any(v < 0 for v in resolved):
        raise BaselineError(Codes.INVALID_SCORE, "Checkpoint aggregation weights are not a normalized nonnegative vector")

    receipt = {
        "schema": SCHEMA,
        "passed": True,
        "synthetic": bool(synthetic),
        "backend": backend,
        "features_id": manifest.get("features_id"),
        "manifest_sha256": manifest_identity(manifest),
        "identity_hash": manifest.get("identity_hash"),
        "training_identity_hash": manifest.get("training_identity_hash"),
        "checkpoints": list(checkpoints),
        "checkpoint_hashes": dict(checkpoint_hashes),
        "mc_samples": manifest.get("mc_samples"),
        "reward": manifest.get("reward"),
        "policy": manifest.get("policy_variant"),
        "do_normalize": manifest.get("do_normalize"),
        "reduction": (manifest.get("identity") or {}).get("reduction"),
        "projection": (manifest.get("identity") or {}).get("projection"),
        "normalization": expected_normalization,
        "checkpoint_aggregation": {
            "rule": manifest.get("weight_rule"),
            "raw": rates if manifest.get("weight_rule") == "epoch_average_lr" else weights,
            "weights": resolved,
            "weights_hash": digest(resolved),
        },
        "tasks_sha256": digest(task_rows),
        "task_file_sha256": sha256_file(task_file) if task_file else None,
        "implementation": {
            "module": IMPLEMENTATION,
            "source_sha256": _source_hash(),
            "collector_source_sha256": sha256_file(Path(__file__).with_name("collector.py")),
            "reward_source_sha256": sha256_file(Path(__file__).with_name("reward_gradient.py")),
        },
        "checks": {
            "numeric_recompute": True,
            "sign_convention": True,
            "sum_nll": True,
            "different_lengths": True,
            "normalization": True,
            "checkpoint_aggregation": True,
        },
        "numeric": {
            "tasks_checked": checked,
            "max_abs_error": max_abs,
            "max_cosine_error": max_cos,
            "rollout_lengths": sorted(lengths),
            "checkpoint_count": len(checkpoints),
        },
        "reward_diagnostics": [reward_diagnostics([r["reward"] for r in task["rollouts"]]) for task in tasks],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    output = Path(output)
    write_json(output, receipt)
    if not synthetic:
        manifest["sign_check_features_id"] = manifest.get("features_id")
        manifest["sign_check"] = "passed"
        manifest["sign_check_receipt"] = str(output.resolve())
        manifest["sign_check_receipt_sha256"] = sha256_file(output)
        manifest.pop("features_id", None)
        manifest["features_id"] = digest(manifest)
        write_json(manifest_path, manifest)
    return receipt


def build_sketch(manifest, *, device="cpu", block_size=128):
    identity = (manifest.get("identity") or {}).get("projection") or {}
    kind = identity.get("projector", "trak")
    if kind in ("trak_rademacher_dense_v1", "torch_rademacher"):
        kind = "torch_rademacher"
    elif kind == "trak_rademacher_v1":
        kind = "trak"
    return make_projector(kind, int(identity["dimension"]), int(identity["seed"]), block_size=block_size, device=device)


def read_tasks(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise BaselineError(Codes.INVALID_CONFIG, "Task file is empty", path=str(path))
    return rows
