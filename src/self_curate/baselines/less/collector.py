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
    """Write one feature matrix per warmup checkpoint.

    ``records`` maps sample_id -> raw record (from the pool file, ID-keyed).
    Returns {checkpoint_name: (key, ids)}.
    """
    import torch as tor

    rank, world = shard
    ids = [sample_id for index, sample_id in enumerate(pool.ids) if index % world == rank]
    if not ids:
        raise BaselineError(Codes.INVALID_CONFIG, "This shard has no pool rows", rank=rank, world=world)
    outputs = {}
    for checkpoint in checkpoints:
        name = Path(checkpoint).name
        checkpoint_hash = checkpoint_digest(checkpoint)
        moments = (
            load_optimizer_moments(checkpoint, parameters, device=device) if adam else None
        )
        rows, kept = [], []
        for sample_id in ids:
            batch = tensorize(encode(records[sample_id]), device)
            projected, valid = _direction_for_sample(
                model, batch, parameters, moments, sketch, tor, adam=adam
            )
            rows.append(projected.detach().float().cpu().numpy())
            kept.append(sample_id)
            if ledger is not None:
                ledger.append(
                    "train_gradient",
                    response_tokens=valid,
                    candidate_unique_ids=1,
                    checkpoint=name,
                )
        import numpy as np

        matrix = np.stack(rows)
        key = cache.key(role="train", checkpoint=name, extra={"checkpoint_hash": checkpoint_hash})
        cache.write(
            key,
            ids=kept,
            matrix=matrix,
            meta={"checkpoint": name, "checkpoint_hash": checkpoint_hash, "gradient_type": "adam" if adam else "sgd", "rows": len(kept)},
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
    """Reference-answer gradients for LESS target groups.

    ``tasks`` is a list of dicts: {"sample_id", "group", "record"}.
    ``encode(record)`` produces input_ids/labels/attention_mask.
    """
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
            batch = tensorize(encode(task["record"]), device)
            projected, valid = _direction_for_sample(
                model, batch, parameters, moments, sketch, tor, adam=adam
            )
            by_group.setdefault(task.get("group") or "all", []).append(
                projected.detach().float().cpu().numpy()
            )
            if ledger is not None:
                ledger.append("train_gradient", response_tokens=valid, candidate_unique_ids=1, checkpoint=name, role="dev")
        import numpy as np

        for group, rows in sorted(by_group.items()):
            key = cache.key(role="dev", checkpoint=name, extra={"group": group, "checkpoint_hash": checkpoint_hash})
            cache.write(
                key,
                ids=[task["sample_id"] for task in tasks if (task.get("group") or "all") == group],
                matrix=np.stack(rows),
                meta={"checkpoint": name, "group": group, "checkpoint_hash": checkpoint_hash, "gradient_type": "adam" if adam else "sgd"},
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
