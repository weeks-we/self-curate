"""Real GPU feature collection for LESS.

Pipeline: warmup LoRA checkpoints (with optimizer state) -> one backward per
candidate sample -> Adam direction from the frozen warmup moments -> CountSketch
-> row-normalized feature cache.  Training-side features are shared with NICE;
development-side features are reference-answer gradients at the same checkpoints.

The collector is deliberately injectable (``encode``, ``model``, ``parameters``)
so the arithmetic can be checked on CPU with a tiny model.
"""

from __future__ import annotations

from pathlib import Path

from ..common import digest
from ..errors import BaselineError, Codes
from ..gpu import tensorize
from .adam_features import AdamMoments
from .projection import flatten_direction, load_optimizer_moments


def checkpoint_digest(path):
    """Content hash of one checkpoint directory (adapter/optimizer state, not just name)."""
    from ..common import sha256_file

    root = Path(path)
    files = [p for p in sorted(root.rglob("*")) if p.is_file()]
    if not files:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Checkpoint directory is empty", path=str(root))
    return digest({str(file.relative_to(root)).replace("\\", "/"): sha256_file(file) for file in files})


def _partial_identity(cache, key, sample_id, extra=None):
    return digest({"schema": "gradient-feature-part-v1",
                   "cache_identity_hash": cache.identity_hash,
                   "parent_key": key, "sample_id": sample_id,
                   "extra": extra or {}})


def _read_partial(cache, key, sample_id, expected_dimension, extra=None):
    """Read a content-bound per-sample projected vector if complete and valid."""
    import numpy as np
    from pathlib import Path
    from ..common import read_json, sha256_file
    ident = _partial_identity(cache, key, sample_id, extra)
    folder = Path(cache.root) / "partial" / ident[:2] / ident
    meta_path, vec_path = folder / "meta.json", folder / "vector.npy"
    if not (meta_path.is_file() and vec_path.is_file()):
        return None
    try:
        meta = read_json(meta_path)
        if meta.get("schema") != "gradient-feature-part-v1" or meta.get("identity") != ident:
            return None
        if meta.get("part_hash") != digest({k: v for k, v in meta.items() if k != "part_hash"}):
            return None
        if sha256_file(vec_path) != meta.get("vector_sha256"):
            return None
        vector = np.load(vec_path)
        if vector.shape != (int(expected_dimension),) or str(vector.dtype) != "float32":
            return None
        return vector, meta
    except Exception:
        return None


def _write_partial(cache, key, sample_id, vector, *, valid_tokens=0, extra=None, info=None):
    import numpy as np
    from pathlib import Path
    from ..common import write_json, sha256_file
    ident = _partial_identity(cache, key, sample_id, extra)
    folder = Path(cache.root) / "partial" / ident[:2] / ident
    folder.mkdir(parents=True, exist_ok=True)
    vec_path = folder / "vector.npy"
    if vec_path.exists():
        return
    arr = np.asarray(vector, dtype=np.float32)
    np.save(vec_path, arr)
    meta = {"schema": "gradient-feature-part-v1", "identity": ident,
            "cache_identity_hash": cache.identity_hash, "parent_key": key,
            "sample_id": sample_id, "shape": list(arr.shape),
            "vector_sha256": sha256_file(vec_path),
            "valid_tokens": int(valid_tokens), "info": info or {}, "complete": True}
    meta["part_hash"] = digest(meta)
    write_json(folder / "meta.json", meta)


def _forward_loss(model, batch, tor):
    labels = batch["labels"]
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = outputs.logits[:, :-1, :].float()
    target = labels[:, 1:]
    loss = tor.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        target.reshape(-1),
        ignore_index=-100,
    )
    valid = int((target != -100).sum().item())
    if valid == 0:
        raise BaselineError(Codes.INVALID_SCORE, "Sample has no supervised token")
    return loss, valid


def _direction_for_sample(model, batch, parameters, moments, sketch, tor, *, adam):
    loss, valid = _forward_loss(model, batch, tor)
    grads = tor.autograd.grad(loss, [p for _, p in parameters], allow_unused=True, retain_graph=False)
    direction = flatten_direction(
        grads,
        parameters,
        moments=moments if adam else None,
        beta1=AdamMoments().beta1,
        beta2=AdamMoments().beta2,
        eps=AdamMoments().eps,
    )
    projected = sketch.project(direction)
    # Row normalization matches merge_and_normalize_info.
    norm = tor.linalg.vector_norm(projected.float())
    if norm > 0:
        projected = projected / norm
    return projected, valid


def collect_train_features(
    *,
    pool,
    records,
    encode,
    model,
    parameters,
    sketch,
    cache,
    checkpoints,
    device,
    adam=True,
    shard=(0, 1),
    ledger=None,
):
    """Write one feature matrix per warmup checkpoint with per-sample resume."""
    import numpy as np
    import torch as tor

    rank, world = shard
    ids = [sample_id for index, sample_id in enumerate(pool.ids) if index % world == rank]
    if not ids:
        raise BaselineError(Codes.INVALID_CONFIG, "This shard has no pool rows", rank=rank, world=world)
    outputs = {}
    for checkpoint in checkpoints:
        name = Path(checkpoint).name
        checkpoint_hash = checkpoint_digest(checkpoint)
        parent_key = cache.key(role="train", checkpoint=name, extra={"checkpoint_hash": checkpoint_hash})
        if cache.exists(parent_key):
            matrix, meta = cache.read(parent_key, expected_ids=ids)
            outputs[name] = (parent_key, list(ids))
            if ledger is not None:
                ledger.append("train_gradient", cache_hit=True, rows_reused=len(ids),
                              checkpoint=name, note="aggregate feature cache hit")
            continue
        moments = (load_optimizer_moments(checkpoint, parameters, device=device) if adam else None)
        rows, kept = [], []
        reused_parts = 0
        computed_parts = 0
        for sample_id in ids:
            cached = _read_partial(cache, parent_key, sample_id, sketch.dimension) if hasattr(sketch, "dimension") else None
            if cached is None:
                # try against projected dimension from projector identity
                dimension = int(getattr(sketch, "dimension", getattr(sketch, "projection_dim", 0)) or 0)
                cached = _read_partial(cache, parent_key, sample_id, dimension) if dimension else None
            if cached is not None:
                projected, part_meta = cached
                rows.append(projected)
                kept.append(sample_id)
                reused_parts += 1
                if ledger is not None:
                    ledger.append("train_gradient", response_tokens=int(part_meta.get("valid_tokens", 0)),
                                  candidate_unique_ids=0, checkpoint=name, cache_hit=True)
                continue
            batch = tensorize(encode(records[sample_id]), device)
            projected, valid = _direction_for_sample(
                model, batch, parameters, moments, sketch, tor, adam=adam
            )
            vector = projected.detach().float().cpu().numpy()
            _write_partial(cache, parent_key, sample_id, vector, valid_tokens=valid)
            rows.append(vector)
            kept.append(sample_id)
            computed_parts += 1
            if ledger is not None:
                ledger.append(
                    "train_gradient",
                    response_tokens=valid,
                    candidate_unique_ids=1,
                    checkpoint=name,
                    cache_hit=False,
                )
        matrix = np.stack(rows)
        key = parent_key
        cache.write(
            key,
            ids=kept,
            matrix=matrix,
            meta={"checkpoint": name, "checkpoint_hash": checkpoint_hash,
                  "gradient_type": "adam" if adam else "sgd", "rows": len(kept),
                  "partial_reused_rows": reused_parts, "partial_computed_rows": computed_parts},
        )
        outputs[name] = (key, kept)
    return outputs


def collect_dev_features(
    *,
    tasks,
    encode,
    model_for,
    parameters_for,
    sketch,
    cache,
    checkpoints,
    device,
    adam=True,
    groups=None,
    ledger=None,
):
    """Reference-answer gradients for LESS target groups with per-task resume."""
    import numpy as np
    import torch as tor

    outputs = {}
    for checkpoint in checkpoints:
        name = Path(checkpoint).name
        checkpoint_hash = checkpoint_digest(checkpoint)
        model = model_for(checkpoint)
        parameters = parameters_for(checkpoint)
        moments = (
            load_optimizer_moments(checkpoint, parameters, device=device) if adam else None
        )
        by_group = {}
        for task in tasks:
            group = task.get("group") or "all"
            by_group.setdefault(group, [])
        for group in sorted(by_group):
            group_tasks = [t for t in tasks if (t.get("group") or "all") == group]
            group_ids = [t["sample_id"] for t in group_tasks]
            parent_key = cache.key(role="dev", checkpoint=name,
                                   extra={"group": group, "checkpoint_hash": checkpoint_hash})
            if cache.exists(parent_key):
                cache.read(parent_key, expected_ids=group_ids)
                outputs.setdefault(name, {})[group] = parent_key
                if ledger is not None:
                    ledger.append("train_gradient", candidate_unique_ids=0, checkpoint=name,
                                  role="dev", cache_hit=True)
                continue
            rows = []
            reused_parts = 0
            for task in group_tasks:
                cached = _read_partial(cache, parent_key, task["sample_id"],
                                       int(getattr(sketch, "dimension", 0) or 0), extra={"group": group})
                if cached is not None:
                    vector, part_meta = cached
                    rows.append(vector)
                    reused_parts += 1
                    if ledger is not None:
                        ledger.append("train_gradient", response_tokens=int(part_meta.get("valid_tokens", 0)),
                                      candidate_unique_ids=0, checkpoint=name, role="dev", cache_hit=True)
                    continue
                batch = tensorize(encode(task["record"]), device)
                projected, valid = _direction_for_sample(
                    model, batch, parameters, moments, sketch, tor, adam=adam
                )
                vector = projected.detach().float().cpu().numpy()
                _write_partial(cache, parent_key, task["sample_id"], vector,
                               valid_tokens=valid, extra={"group": group})
                rows.append(vector)
                if ledger is not None:
                    ledger.append("train_gradient", response_tokens=valid,
                                  candidate_unique_ids=1, checkpoint=name, role="dev", cache_hit=False)
            key = parent_key
            cache.write(
                key,
                ids=group_ids,
                matrix=np.stack(rows),
                meta={"checkpoint": name, "group": group, "checkpoint_hash": checkpoint_hash,
                      "gradient_type": "adam" if adam else "sgd", "partial_reused_rows": reused_parts},
            )
            outputs.setdefault(name, {})[group] = key
    return outputs


def feature_identity(*, model_path, model_hash, tokenizer_hash, template_hash, max_length, mask, reduction, adam, layout_hash, sketch, dtype, reward=None, mc=None):
    """Complete identity for the GradientCache; every field changes the features."""
    return {
        "method": "less",
        "pool_fingerprint": None,  # filled by the caller with the pool fingerprint
        "model_hash": model_hash,
        "tokenizer_hash": tokenizer_hash,
        "template_hash": template_hash,
        "max_length": max_length,
        "mask": mask,
        "reduction": reduction,
        "gradient_type": "adam" if adam else "sgd",
        "adam": {**AdamMoments().to_dict(), "optimizer_state": "present" if adam else "absent"},
        "parameter_layout_hash": layout_hash,
        "projection": sketch.identity(),
        "projection_dtype": "float32",
        "feature_dtype": "float32",
        "reward": reward,
        "mc": mc,
        "model_path": str(Path(model_path).resolve()),
        "dtype": dtype,
    }
