"""NICE development-side gradients on GPU.

Per development task: generate MC rollouts at a warmup checkpoint, score them
with the official verifier, then teacher-force the kept sequences at the *same*
checkpoint and accumulate ``sum_i R_i * grad(sum_t -log p)``.  The collector
projects and row-normalizes the result, matching ``matching_nice``'s input.

Generation and reward are injected so the GPU script can use vLLM/HF and the
official TACO/math/IF executors, while CPU tests use fakes.
"""

from __future__ import annotations

from pathlib import Path

from ..errors import BaselineError, Codes
from ..less.collector import checkpoint_digest
from .reward_gradient import kept_weights, reward_diagnostics


def _sum_nll(model, batch, tor):
    labels = batch["labels"]
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = outputs.logits[:, :-1, :].float()
    target = labels[:, 1:]
    loss = tor.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        target.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    supervised = int((target != -100).sum().item())
    if supervised < 1:
        raise BaselineError(Codes.INVALID_SCORE, "Rollout has no supervised tokens")
    return loss, supervised


def collect_target_features(
    *,
    tasks,
    checkpoints,
    model_for,
    parameters_for,
    sketch,
    cache,
    device,
    policy="vanilla",
    do_normalize=False,
    worst_case_protect=True,
    ledger=None,
):
    """Write one dev-feature matrix per checkpoint/group.

    Task schema::

        {"sample_id": str, "group": str, "prompt_ids": [int],
         "rollouts": [{"ids": [int], "reward": float}],
         "reference": {"ids": [int], "reward": float}}
    """
    import numpy as np
    import torch as tor

    from ..less.collector import _read_partial, _write_partial
    outputs = {}
    for checkpoint in checkpoints:
        checkpoint_path = Path(checkpoint)
        name = checkpoint_path.name if checkpoint_path.exists() else str(checkpoint)
        checkpoint_hash = checkpoint_digest(checkpoint)
        model = model_for(checkpoint)
        parameters = parameters_for(checkpoint)
        by_group = {}
        for task in tasks:
            prompt_ids = list(task["prompt_ids"])
            if not prompt_ids:
                raise BaselineError(Codes.INVALID_SCORE, "NICE development task needs a nonempty prompt")
            group = task.get("group") or "all"
            parent_key = cache.key(role="dev", checkpoint=name,
                                   extra={"group": group, "checkpoint_hash": checkpoint_hash})
            dimension = int(sketch.dimension)
            cached = _read_partial(cache, parent_key, task["sample_id"], dimension,
                                   extra={"group": group, "policy": policy,
                                          "do_normalize": do_normalize})
            if cached is not None:
                vector, part_meta = cached
                by_group.setdefault(group, []).append((task["sample_id"], vector))
                if ledger is not None:
                    ledger.append("dev_generation", response_tokens=int(part_meta.get("valid_tokens", 0)),
                                  candidate_unique_ids=0, checkpoint=name, cache_hit=True)
                    ledger.append("dev_gradient", candidate_unique_ids=0, checkpoint=name,
                                  cache_hit=True)
                continue

            def encode(ids):
                labels = [-100] * len(prompt_ids) + list(ids)
                return {
                    "input_ids": tor.tensor([list(prompt_ids) + list(ids)], dtype=tor.long, device=device),
                    "labels": tor.tensor([labels], dtype=tor.long, device=device),
                    "attention_mask": tor.ones((1, len(prompt_ids) + len(ids)), dtype=tor.long, device=device),
                }

            def supervised_count(ids):
                if not isinstance(ids, list) or not ids:
                    raise BaselineError(Codes.INVALID_SCORE, "NICE rollout has no generated tokens")
                return len(ids) - (1 if not prompt_ids else 0)

            rollouts = task["rollouts"]
            if not isinstance(rollouts, list) or not rollouts:
                raise BaselineError(Codes.INVALID_SCORE, "NICE development task has no rollouts")
            rewards = [float(rollout["reward"]) for rollout in rollouts]
            token_counts = [supervised_count(rollout["ids"]) for rollout in rollouts]
            kept, info = kept_weights(
                rewards,
                float(task["reference"]["reward"]),
                policy=policy,
                tokens=token_counts,
                do_normalize=do_normalize,
                worst_case_protect=worst_case_protect,
            )
            accumulator = None
            used = 0
            if kept:
                for index, weight in kept:
                    batch = encode(rollouts[index]["ids"])
                    loss, supervised = _sum_nll(model, batch, tor)
                    if supervised != token_counts[index]:
                        raise BaselineError(
                            Codes.INVALID_SCORE,
                            "NICE supervised token count differs from the rollout token count",
                            expected=token_counts[index],
                            actual=supervised,
                        )
                    grads = tor.autograd.grad(loss, [p for _, p in parameters], allow_unused=True)
                    flat = tor.cat(
                        [
                            (gradient if gradient is not None else tor.zeros_like(parameter)).reshape(-1)
                            for (_, parameter), gradient in zip(parameters, grads)
                        ]
                    ).float()
                    accumulator = flat * weight if accumulator is None else accumulator + flat * weight
                    used += 1
            elif info["fallback"]:
                reference_ids = task["reference"]["ids"]
                reference_count = supervised_count(reference_ids)
                batch = encode(reference_ids)
                loss, supervised = _sum_nll(model, batch, tor)
                if supervised != reference_count:
                    raise BaselineError(
                        Codes.INVALID_SCORE,
                        "NICE reference supervised token count differs",
                        expected=reference_count,
                        actual=supervised,
                    )
                grads = tor.autograd.grad(loss, [p for _, p in parameters], allow_unused=True)
                flat = tor.cat(
                    [
                        (gradient if gradient is not None else tor.zeros_like(parameter)).reshape(-1)
                        for (_, parameter), gradient in zip(parameters, grads)
                    ]
                ).float()
                scale = 1.0 if do_normalize else float(reference_count)
                accumulator = flat * (float(task["reference"]["reward"]) * scale)
                used = 1
            projected = (
                sketch.project(accumulator)
                if accumulator is not None
                else tor.zeros(dimension, dtype=tor.float32, device=device)
            )
            norm = tor.linalg.vector_norm(projected)
            if norm > 0:
                projected = projected / norm
            vector = projected.detach().float().cpu().numpy()
            _write_partial(cache, parent_key, task["sample_id"], vector,
                           valid_tokens=sum(token_counts), extra={"group": group, "policy": policy,
                                                                  "do_normalize": do_normalize},
                           info={"kept": used, "fallback": bool(info.get("fallback"))})
            by_group.setdefault(group, []).append((task["sample_id"], vector))
            if ledger is not None:
                ledger.append(
                    "dev_generation",
                    response_tokens=sum(token_counts),
                    candidate_unique_ids=1,
                    checkpoint=name,
                    kept=used,
                    cache_hit=False,
                )
                ledger.append(
                    "dev_gradient",
                    candidate_unique_ids=1,
                    checkpoint=name,
                    reward_nonzero=reward_diagnostics(rewards)["nonzero"],
                    cache_hit=False,
                )
        for group, rows in sorted(by_group.items()):
            key = cache.key(role="dev", checkpoint=name, extra={"group": group, "checkpoint_hash": checkpoint_hash})
            if cache.exists(key):
                cache.read(key, expected_ids=[sample_id for sample_id, _ in rows])
            else:
                cache.write(
                    key,
                    ids=[sample_id for sample_id, _ in rows],
                    matrix=np.stack([vector for _, vector in rows]),
                    meta={"checkpoint": name, "checkpoint_hash": checkpoint_hash, "group": group,
                          "policy": policy, "do_normalize": do_normalize},
                )
            outputs.setdefault(name, {})[group] = key
    return outputs
