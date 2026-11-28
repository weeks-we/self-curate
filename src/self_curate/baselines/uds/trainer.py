"""UDS inside the project's HF/FSDP2 training loop.

Upstream overrides ``Trainer.training_step``: a no-grad candidate forward produces
logits, the selector picks ``k_base`` rows, and only those rows go through the
loss/backward.  The same logic is provided here as two pure functions plus an
optional ``UDSTrainer`` subclass.

The candidate microbatch is **not** the effective update batch; the trainer's
gradient accumulation and world size still apply to the selected rows.
"""

from __future__ import annotations

from ..errors import BaselineError, Codes


def candidate_logits(model, inputs):
    import torch

    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )
    return outputs.logits


def select_and_subset(logits, inputs, selector, *, step, sample_ids=None):
    import torch

    if logits.ndim != 3:
        raise BaselineError(Codes.INVALID_SCORE, "Expected (B, T, V) logits", shape=list(logits.shape))
    mask = inputs.get("attention_mask")
    if mask is not None and hasattr(mask, "detach"):
        mask = mask.detach().to("cpu").numpy()
    indices, meta = selector.select_indices(
        logits.detach().float().cpu().numpy(),
        sample_ids=sample_ids,
        step=step,
        mask=mask,
    )
    if not indices:
        raise BaselineError(Codes.BUDGET_EXHAUSTED, "UDS selected no rows", step=step)
    subset = {}
    for key, value in inputs.items():
        subset[key] = value[indices] if torch.is_tensor(value) else value
    chosen = None if sample_ids is None else [sample_ids[i] for i in indices]
    return subset, {"indices": indices, "sample_ids": chosen, **(meta or {})}


def planned_update_batch(world_size, selected_per_microbatch, gradient_accumulation_steps):
    for name, value in (("world_size", world_size), ("selected_per_microbatch", selected_per_microbatch), ("gradient_accumulation_steps", gradient_accumulation_steps)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BaselineError(Codes.INVALID_CONFIG, f"{name} must be a positive integer", value=repr(value))
    return world_size * selected_per_microbatch * gradient_accumulation_steps


def uds_state_path(directory, rank):
    """Per-rank selector state; a shared file would change the sampling trace."""
    from pathlib import Path

    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise BaselineError(Codes.INVALID_CONFIG, "rank must be a nonnegative integer", rank=repr(rank))
    return Path(directory) / f"uds-state-rank{rank}.json"


def uds_training_step(self, model, inputs, *args, **kwargs):
    """One UDS training step; separated from the Trainer subclass for CPU checks."""
    model.train()
    inputs = self._prepare_inputs(inputs)
    sample_ids = inputs.pop("sample_ids", None)
    kwargs.pop("num_items_in_batch", None)
    step = int(self.state.global_step)
    if step >= self.uds_start_step:
        logits = candidate_logits(model, inputs)
        small, meta = select_and_subset(
            logits,
            inputs,
            self.uds_selector,
            step=step,
            sample_ids=sample_ids,
        )
        del logits
        self.uds_last_selection = meta
    else:
        small = inputs
    if self.uds_account is not None:
        self.uds_account(small)
    self.uds_micro_step += 1
    selected_tokens = int((small["labels"][..., 1:] != -100).sum().item()) if small.get("labels") is not None else 0
    self.uds_spent += self._selected_tokens(small)
    if self.uds_token_budget is not None and self.uds_spent > self.uds_token_budget:
        self.uds_overrun_tokens = self.uds_spent - self.uds_token_budget
    # Stop only after a complete optimizer update.  global_step counts optimizer
    # updates, not microbatches; use Accelerate's sync flag when available and a
    # microbatch counter otherwise.
    if self.uds_token_budget is not None and self.uds_spent >= self.uds_token_budget:
        self.uds_stop_pending = True
    accumulation = max(1, int(self.args.gradient_accumulation_steps))
    sync = getattr(getattr(self, "accelerator", None), "sync_gradients", None)
    if sync is None:
        sync = self.uds_micro_step % accumulation == 0
    if self.uds_stop_pending and sync and getattr(self, "control", None) is not None:
        self.control.should_training_stop = True
        self.control.should_save = True
        self.uds_stop_pending = False
        self.uds_stopped_at_boundary = True
        self.uds_stop_step = int(self.state.global_step) + 1
    with self.compute_loss_context_manager():
        loss = self.compute_loss(model, small, num_items_in_batch=selected_tokens)
    self.accelerator.backward(loss)
    if self.args.n_gpu > 1:
        loss = loss.mean()
    return (loss / self.args.gradient_accumulation_steps).detach()


def make_uds_trainer(base_trainer=None):
    """Return a Trainer subclass with UDS selection.

    ``base_trainer`` lets the caller keep the project's accounted trainer (token
    counters, checkpoint callbacks).  Instantiate with ``uds_selector=...``,
    optional ``uds_account``, ``uds_token_budget`` and
    ``uds_save_fractions`` (default 0.5/1.0 of the budget).
    """
    if base_trainer is None:
        try:
            from transformers import Trainer as base_trainer
        except ImportError as exc:  # pragma: no cover
            raise BaselineError(Codes.BLOCKED_RESOURCE, "UDS trainer needs transformers") from exc

    import torch
    from transformers import TrainerCallback

    class _UDSProgress(TrainerCallback):
        def __init__(self, trainer_ref):
            self.trainer_ref = trainer_ref

        def on_step_end(self, args, state, control, **kwargs):
            trainer = self.trainer_ref
            if not trainer.uds_token_budget or not trainer.uds_save_fractions:
                return control
            budget = trainer.uds_token_budget
            while (
                trainer.uds_next_fraction < len(trainer.uds_save_fractions)
                and trainer.uds_spent >= trainer.uds_save_fractions[trainer.uds_next_fraction] * budget
            ):
                control.should_save = True
                trainer.uds_next_fraction += 1
            return control

    class UDSTrainer(base_trainer):
        def __init__(
            self,
            *args,
            uds_selector=None,
            uds_start_step=0,
            uds_account=None,
            uds_token_budget=None,
            uds_save_fractions=(0.5, 1.0),
            **kwargs,
        ):
            if uds_selector is None:
                raise BaselineError(Codes.INVALID_CONFIG, "UDSTrainer requires uds_selector")
            self.uds_selector = uds_selector
            self.uds_start_step = int(uds_start_step)
            self.uds_account = uds_account
            self.uds_token_budget = int(uds_token_budget) if uds_token_budget else None
            fractions = sorted(float(value) for value in (uds_save_fractions or ()))
            if any(not 0 < value <= 1 for value in fractions) or (fractions and fractions[-1] != 1.0):
                raise BaselineError(
                    Codes.INVALID_CONFIG,
                    "UDS save fractions must be in (0,1] and end at 1.0",
                    fractions=fractions,
                )
            self.uds_save_fractions = fractions
            self.uds_next_fraction = 0
            self.uds_spent = 0
            self.uds_micro_step = 0
            self.uds_overrun_tokens = 0
            self.uds_stop_pending = False
            self.uds_stopped_at_boundary = False
            self.uds_stop_step = None
            self.uds_last_selection = None
            super().__init__(*args, **kwargs)
            self.add_callback(_UDSProgress(self))

        def _selected_tokens(self, small):
            labels = small.get("labels")
            if labels is None:
                return 0
            local = int((labels[..., 1:] != -100).sum().item())
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                total = torch.tensor([local], device=labels.device, dtype=torch.long)
                torch.distributed.all_reduce(total)
                return int(total.item())
            return local

        def training_step(self, model, inputs, *args, **kwargs):
            return uds_training_step(self, model, inputs, *args, **kwargs)

        def _uds_state(self):
            budget = self.uds_token_budget
            if budget is None:
                budget_status = "not_configured"
                shortfall = None
                overrun = 0
            else:
                budget_status = "reached" if self.uds_spent >= budget else "insufficient"
                shortfall = max(0, budget - self.uds_spent)
                overrun = max(0, self.uds_spent - budget)
            return {
                "schema": "baseline-uds-state-v1",
                "selector": self.uds_selector.state_dict(),
                "spent_response_tokens": self.uds_spent,
                "token_budget": budget,
                "budget_status": budget_status,
                "shortfall_tokens": shortfall,
                "overrun_tokens": overrun,
                "last_optimizer_step": int(self.state.global_step),
                "micro_step": self.uds_micro_step,
                "stopped_at_boundary": self.uds_stopped_at_boundary,
                "stop_pending": self.uds_stop_pending,
                "stop_step": self.uds_stop_step,
                "global_step": int(self.state.global_step),
            }

        def _process_index(self):
            try:
                return int(self.accelerator.process_index)
            except Exception:  # pragma: no cover
                return 0

        def _save_checkpoint(self, model, trial, metrics=None):
            super()._save_checkpoint(model, trial, metrics)
            from pathlib import Path

            from ..common import write_json

            rank = self._process_index()
            folder = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            folder.mkdir(parents=True, exist_ok=True)
            # Every rank has its own candidate stream and therefore its own queue.
            # No barrier: a save must not deadlock if a rank skips the callback.
            write_json(uds_state_path(folder, rank), self._uds_state())

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            result = super()._load_from_checkpoint(resume_from_checkpoint, model)
            from pathlib import Path

            from ..common import read_json

            rank = self._process_index()
            path = uds_state_path(resume_from_checkpoint, rank)
            if not path.exists():
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "UDS resume needs this rank's selector state; refusing to reuse another rank's queue",
                    checkpoint=str(resume_from_checkpoint),
                    rank=rank,
                )
            payload = read_json(path)
            self.uds_selector.load_state_dict(payload["selector"])
            self.uds_spent = int(payload.get("spent_response_tokens", 0))
            if payload.get("token_budget") is not None:
                self.uds_token_budget = int(payload["token_budget"])
            self.uds_overrun_tokens = max(0, self.uds_spent - self.uds_token_budget) if self.uds_token_budget else 0
            self.uds_micro_step = int(payload.get("micro_step", 0))
            self.uds_stopped_at_boundary = bool(payload.get("stopped_at_boundary", False))
            self.uds_stop_step = payload.get("stop_step")
            if self.uds_token_budget:
                self.uds_next_fraction = sum(
                    1
                    for fraction in self.uds_save_fractions
                    if self.uds_spent >= fraction * self.uds_token_budget
                )
            return result

        def train(self, *args, **kwargs):
            result = super().train(*args, **kwargs)
            from pathlib import Path

            from ..common import write_json

            rank = self._process_index()
            local = {
                "rank": rank,
                "queue_count": self.uds_selector.queue.count,
                "history_count": self.uds_selector.history_count,
                "spent_response_tokens": self.uds_spent,
            }
            ranks = [local]
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                gathered = [None] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(gathered, local)
                ranks = [row for row in gathered if row is not None]
            if rank == 0:
                budget_state = self._uds_state()
                write_json(
                    Path(self.args.output_dir) / "uds-summary.json",
                    {
                        "schema": "baseline-uds-summary-v1",
                        "status": "completed" if budget_state["budget_status"] != "insufficient" else "incomplete_budget",
                        "budget_status": budget_state["budget_status"],
                        "token_budget": self.uds_token_budget,
                        "global_spent_response_tokens": self.uds_spent,
                        "shortfall_tokens": budget_state["shortfall_tokens"],
                        "overrun_tokens": budget_state["overrun_tokens"],
                        "last_optimizer_step": budget_state["last_optimizer_step"],
                        "stopped_at_boundary": self.uds_stopped_at_boundary,
                        "stop_pending": self.uds_stop_pending,
                        "epochs_completed": self.state.epoch,
                        "selected_examples": self.uds_selector.history_count,
                        "tail_batches": self.uds_selector.tail_batches,
                        "ranks": ranks,
                        "per_rank_state": "checkpoint-*/uds-state-rank<rank>.json",
                    },
                )
            return result

    return UDSTrainer


def effective_update_batch_check(*, world_size, selected_per_microbatch, gradient_accumulation_steps, configured_global_batch):
    """Refuse a configuration whose update batch was silently changed.

    With unequal sequence lengths the closed form is only a plan; the measured
    count is what the receipt must report.
    """
    expected = world_size * selected_per_microbatch * gradient_accumulation_steps
    if expected != configured_global_batch:
        raise BaselineError(
            Codes.INVALID_CONFIG,
            "UDS effective update batch differs from the configured global batch",
            expected=expected,
            configured=configured_global_batch,
            note="candidate_microbatch is not the update batch",
        )
    return expected
