"""Checkpoint collection for token-budgeted UDS runs.

A UDS run stops when the selected response-token budget is reached, so it may not
end on a whole epoch.  Checkpoints are identified by their saved step, must carry
the per-rank selector state, and are evaluated as ``progress-NN`` nodes rather
than ``epoch-NN`` nodes.  Missing or malformed nodes fail closed.
"""

from __future__ import annotations

from pathlib import Path

from ...experiments.ordinary.common import read
from ...experiments.ordinary.epoch_checkpoints import has_weights
from ..common import digest
from ..errors import BaselineError, Codes


def collect_dynamic(output, *, world_size=1):
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "world_size must be a positive integer", value=repr(world_size))
    root = Path(output).resolve()
    found = []
    for folder in sorted(root.glob("checkpoint-*")):
        if not folder.is_dir():
            continue
        if not folder.resolve().is_relative_to(root):
            raise BaselineError(Codes.INTEGRITY, "UDS checkpoint escapes the training output", path=str(folder))
        state = read(folder / "trainer_state.json")
        step = state.get("global_step")
        if folder.name != f"checkpoint-{step}":
            raise BaselineError(
                Codes.INTEGRITY,
                "UDS checkpoint name and global step differ",
                path=str(folder),
                step=step,
            )
        if not has_weights(folder):
            raise BaselineError(Codes.INTEGRITY, "UDS checkpoint has no model weights", path=str(folder))
        rank_states = []
        for rank in range(world_size):
            rank_file = folder / f"uds-state-rank{rank}.json"
            if not rank_file.exists():
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "UDS checkpoint lacks a rank's selector state; refusing to evaluate a different trajectory",
                    path=str(folder),
                    rank=rank,
                    world_size=world_size,
                )
            payload = read(rank_file)
            if payload.get("schema") != "baseline-uds-state-v1":
                raise BaselineError(Codes.INTEGRITY, "Unsupported UDS state schema", rank=rank, path=str(rank_file))
            if int(payload.get("global_step", -1)) != int(step):
                raise BaselineError(
                    Codes.INTEGRITY,
                    "UDS rank state belongs to another step",
                    rank=rank,
                    state_step=payload.get("global_step"),
                    checkpoint_step=step,
                )
            selector = payload.get("selector") or {}
            identity = selector.get("identity")
            if identity is None:
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "UDS rank state lacks the selector identity",
                    rank=rank,
                    path=str(rank_file),
                )
            rank_states.append((rank, payload, digest(identity)))
        reference_rank, reference, reference_identity = rank_states[0]
        for rank, payload, identity in rank_states[1:]:
            if payload.get("token_budget") != reference.get("token_budget"):
                raise BaselineError(
                    Codes.INTEGRITY,
                    "UDS ranks disagree on the token budget",
                    rank=rank,
                    value=payload.get("token_budget"),
                    reference=reference.get("token_budget"),
                )
            if payload.get("spent_response_tokens") != reference.get("spent_response_tokens"):
                raise BaselineError(
                    Codes.INTEGRITY,
                    "UDS ranks disagree on the spent response tokens",
                    rank=rank,
                    value=payload.get("spent_response_tokens"),
                    reference=reference.get("spent_response_tokens"),
                )
            if identity != reference_identity:
                raise BaselineError(
                    Codes.INTEGRITY,
                    "UDS ranks disagree on the selector identity",
                    rank=rank,
                )
        budget = reference.get("token_budget")
        spent = reference.get("spent_response_tokens")
        progress = (float(spent) / float(budget)) if budget else None
        cost_file = folder / "training-cost.json"
        if not cost_file.exists():
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "UDS checkpoint lacks its training-cost receipt; evaluation accounting would be wrong",
                path=str(folder),
            )
        cost = read(cost_file)
        if cost.get("global_step") not in (None, step):
            raise BaselineError(
                Codes.INTEGRITY,
                "UDS training-cost receipt belongs to another step",
                path=str(cost_file),
                cost_step=cost.get("global_step"),
                checkpoint_step=step,
            )
        found.append(
            {
                "epoch": state.get("epoch"),
                "global_step": int(step),
                "path": str(folder.resolve()),
                "progress": progress,
                "token_progress": progress,
                "spent_response_tokens": spent,
                "token_budget": budget,
                "ranks": world_size,
                "node": None,
            }
        )
    if not found:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "No UDS progress checkpoint was saved; the budget never crossed a save fraction",
            path=str(root),
        )
    found.sort(key=lambda row: row["global_step"])
    for index, row in enumerate(found, start=1):
        row["node"] = f"progress-{index:02d}"
    return found


def expected_labels(nodes, benchmarks):
    return [f"{node['node']}/{benchmark}" for node in nodes for benchmark in benchmarks]
