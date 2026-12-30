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


def candidate_logits_chunked(model, inputs, chunk_rows=None):
    """No-grad candidate forward with optional row chunks within one group.

    Splitting rows is memory-only engineering: inputs are sliced in original
    order and logits concatenated.  The caller still treats the result as one
    logical candidate group and performs a single selector/queue update.
    """
    import torch

    batch = int(inputs["input_ids"].shape[0])
    if not chunk_rows or int(chunk_rows) >= batch:
        return candidate_logits(model, inputs)
    chunk_rows = int(chunk_rows)
    if chunk_rows < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "candidate forward chunk_rows must be positive",
                            value=repr(chunk_rows))
    parts = []
    with torch.no_grad():
        for start in range(0, batch, chunk_rows):
            stop = min(batch, start + chunk_rows)
            part = {k: (v[start:stop] if torch.is_tensor(v) else v)
                    for k, v in inputs.items() if k not in ("labels",)}
            outputs = model(input_ids=part["input_ids"],
                            attention_mask=part.get("attention_mask"))
            parts.append(outputs.logits)
    return torch.cat(parts, dim=0)


def select_and_subset(logits, inputs, selector, *, step, sample_ids=None,
                      k_limit=None, chunk_size=None):
    import torch

    if logits.ndim != 3:
        raise BaselineError(Codes.INVALID_SCORE, "Expected (B, T, V) logits", shape=list(logits.shape))
    # Preserve a CUDA tensor for the selector's torch path.  Copying the full
    # (B,T,V) logits tensor to CPU for numpy SVD made a realistic Qwen step take
    # minutes and multiple GB of host RAM; the selector handles both tensor and
    # numpy inputs and keeps identical masks/scores.
    indices, meta = selector.select_indices(
        logits,
        sample_ids=sample_ids,
        step=step,
        mask=inputs.get("attention_mask"),
        k_limit=k_limit,
        chunk_size=chunk_size,
    )
    if not indices:
        # Budget-exhausted candidate forward: no row updates and queue unchanged.
        chosen = []
        meta = {**meta, "indices": [], "sample_ids": chosen}
        return None, meta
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


def _zero_loss(model):
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return torch.zeros((), requires_grad=True)
    return sum(p.sum() for p in params) * 0.0


def _rank_of(trainer):
    try:
        return int(trainer.accelerator.process_index)
    except Exception:
        return 0


def _uds_record_micro_event(trainer):
    try:
        from pathlib import Path
        from self_curate.experiments.ordinary.common import event
        out = Path(trainer.args.output_dir)
        rank = _rank_of(trainer)
        event(out / "ranks" / str(rank), "train_microbatch_progress",
              micro_step=int(getattr(trainer, "uds_micro_step", 0)),
              global_step=int(trainer.state.global_step),
              epoch=float(trainer.state.epoch or 0))
    except Exception:
        pass


def uds_training_step(self, model, inputs, *args, **kwargs):
    """One UDS training step; separated from the Trainer subclass for CPU checks."""
    import torch

    model.train()
    inputs = self._prepare_inputs(inputs)
    sample_ids = inputs.pop("sample_ids", None)
    manifest_indices = inputs.pop("manifest_index", None)
    raw_indices = []
    if manifest_indices is not None:
        if hasattr(manifest_indices, "tolist"):
            manifest_indices = manifest_indices.tolist()
        if not isinstance(manifest_indices, (list, tuple)):
            manifest_indices = [manifest_indices]
        raw_indices = [int(x) for x in manifest_indices]
        # UDS consumes every candidate row in the no-grad forward pass, even
        # though only selected rows update.  Record the original candidate rows
        # as the epoch/rank consumption evidence (never the selected subset
        # only, which would fail the complete-manifest contract at epoch end).
        callback = getattr(self, "uds_record_access", None)
        if callable(callback):
            callback(self.state.epoch, raw_indices)
    kwargs.pop("num_items_in_batch", None)
    step = int(self.state.global_step)
    budget = getattr(self, "uds_budget", None)
    rank = _rank_of(self)
    accumulation = max(1, int(self.args.gradient_accumulation_steps))
    pass_index = int(getattr(self.state, "epoch", 0)) + 1

    # Explicit inert sentinel rows (sampler padding for DDP equal work) carry
    # no research ID and must never be selected, trained or counted.
    real_positions = []
    real_ids = []
    if isinstance(sample_ids, (list, tuple)):
        for i, sid in enumerate(sample_ids):
            if sid is not None:
                real_positions.append(i)
                real_ids.append(sid)
        has_real = bool(real_positions)
        if not has_real:
            # Synchronize budget pass/candidate accounting with an empty step,
            # then backward a zero scalar so every rank participates in DDP.
            if budget is not None:
                budget.prepare_step(pass_index, step, [])
                budget.commit_step(selected_ids=[], selected_tokens=0)
            self.uds_micro_step += 1
            _uds_record_micro_event(self)
            loss = _zero_loss(model)
            if getattr(self, "accelerator", None) is not None:
                self.accelerator.backward(loss)
            return (loss / accumulation).detach()
        if len(real_positions) != len(sample_ids):
            # Keep the logical candidate group on real rows only; sentinels
            # are inert and have zero-length padded tokens.
            keep = torch.tensor(real_positions, dtype=torch.long, device=next(
                (v.device for v in inputs.values() if torch.is_tensor(v)), torch.device("cpu")))
            inputs = {k: (v.index_select(0, keep) if torch.is_tensor(v) and v.ndim > 0
                          and v.shape[0] == len(sample_ids) else v)
                      for k, v in inputs.items()}
            sample_ids = real_ids

    budget_meta = None
    if budget is not None:
        budget_meta = budget.prepare_step(pass_index, step, real_ids)
        cap = int(budget_meta["rank_cap"])
    else:
        cap = None
    if step >= self.uds_start_step and (budget is None or cap > 0):
        logits = candidate_logits_chunked(
            model, inputs, getattr(self, "uds_candidate_chunk_rows", None))
        small, meta = select_and_subset(
            logits,
            inputs,
            self.uds_selector,
            step=step,
            sample_ids=sample_ids,
            k_limit=cap,
            chunk_size=getattr(self, "uds_scoring_chunk_rows", None),
        )
        del logits
        self.uds_last_selection = meta
    elif budget is not None and cap == 0:
        # Budget already full for this pass: still run the no-grad candidate
        # forward so selection/candidate accounting is complete, but select 0.
        logits = candidate_logits_chunked(
            model, inputs, getattr(self, "uds_candidate_chunk_rows", None))
        small, meta = select_and_subset(
            logits, inputs, self.uds_selector, step=step, sample_ids=sample_ids,
            k_limit=0, chunk_size=getattr(self, "uds_scoring_chunk_rows", None))
        del logits
        self.uds_last_selection = meta
    else:
        small = inputs
        meta = None

    if small is None:
        # Budget-cap 0: no backward sample contribution; zero-loss keeps DDP
        # collective gradients synchronized without adding a research row.
        selected_tokens = 0
        if budget is not None:
            budget.commit_step(selected_ids=[], selected_tokens=0)
        if self.uds_account is not None:
            # account selected rows only; zero rows
            pass
        self.uds_micro_step += 1
        _uds_record_micro_event(self)
        loss = _zero_loss(model)
        if getattr(self, "accelerator", None) is not None:
            self.accelerator.backward(loss)
        return (loss / accumulation).detach()

    if self.uds_account is not None:
        self.uds_account(small)
    self.uds_micro_step += 1
    _uds_record_micro_event(self)
    selected_tokens = int((small["labels"][..., 1:] != -100).sum().item()) if small.get("labels") is not None else 0
    self.uds_spent += self._selected_tokens(small)
    if self.uds_token_budget is not None and self.uds_spent > self.uds_token_budget:
        self.uds_overrun_tokens = self.uds_spent - self.uds_token_budget
    if budget is not None:
        selected_ids = list((meta or {}).get("sample_ids") or [])
        budget.commit_step(selected_ids=selected_ids,
                           selected_tokens=int(self._selected_tokens(small)))
        self.uds_budget_meta = budget_meta
    # Stop only after a complete optimizer update.  global_step counts optimizer
    # updates, not microbatches; use Accelerate's sync flag when available and a
    # microbatch counter otherwise.
    if self.uds_token_budget is not None and self.uds_spent >= self.uds_token_budget:
        self.uds_stop_pending = True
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
    return (loss / accumulation).detach()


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
            uds_record_access=None,
            uds_token_budget=None,
            uds_save_fractions=(0.5, 1.0),
            uds_budget=None,
            uds_candidate_chunk_rows=None,
            uds_scoring_chunk_rows=None,
            uds_manifest_writer=None,
            **kwargs,
        ):
            if uds_selector is None:
                raise BaselineError(Codes.INVALID_CONFIG, "UDSTrainer requires uds_selector")
            self.uds_selector = uds_selector
            self.uds_start_step = int(uds_start_step)
            self.uds_account = uds_account
            self.uds_record_access = uds_record_access
            self.uds_token_budget = int(uds_token_budget) if uds_token_budget else None
            self.uds_budget = uds_budget
            self.uds_candidate_chunk_rows = uds_candidate_chunk_rows
            self.uds_scoring_chunk_rows = uds_scoring_chunk_rows
            self.uds_manifest_writer = uds_manifest_writer
            self.uds_budget_meta = None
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
            payload = {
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
                "epoch": int(round(float(self.state.epoch or 0))) if self.state.epoch is not None else 0,
            }
            if self.uds_budget is not None:
                payload["count_budget"] = self.uds_budget.state_dict()
                payload["count_budget_summary"] = self.uds_budget.summary()
            return payload

        def _process_index(self):
            try:
                return int(self.accelerator.process_index)
            except Exception:  # pragma: no cover
                return 0

        def _save_checkpoint(self, model, trial, *args, **kwargs):
            # transformers 5.22 defines Trainer._save_checkpoint(model, trial)
            # (no metrics argument), while older callers/forks may pass metrics
            # positionally or by keyword.  Forward only parameters accepted by
            # the actual parent without swallowing a real error raised inside
            # the parent save.
            import inspect

            parent = super()._save_checkpoint
            parameters = list(inspect.signature(parent).parameters.values())
            if any(p.kind == p.VAR_POSITIONAL for p in parameters):
                parent(model, trial, *args, **kwargs)
            else:
                positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
                extra_allowed = max(0, len(positional) - 2)
                allowed_kwargs = {k: v for k, v in kwargs.items() if k in {p.name for p in parameters}}
                parent(model, trial, *args[:extra_allowed], **allowed_kwargs)
            from pathlib import Path

            from ..common import write_json

            rank = self._process_index()
            folder = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            folder.mkdir(parents=True, exist_ok=True)
            # Every rank has its own candidate stream and therefore its own queue.
            # No barrier: a save must not deadlock if a rank skips the callback.
            write_json(uds_state_path(folder, rank), self._uds_state())
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
            if rank == 0 and callable(self.uds_manifest_writer):
                self.uds_manifest_writer(folder, self.state)
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.barrier()

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None, *args, **kwargs):
            result = super()._load_from_checkpoint(resume_from_checkpoint, model, *args, **kwargs)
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
            if self.uds_budget is not None:
                from .budget import UDSGlobalBudget
                if "count_budget" not in payload:
                    raise BaselineError(Codes.BLOCKED_RESOURCE,
                                        "UDS resume checkpoint lacks global count-budget state")
                identity = self.uds_budget.identity()
                restored = UDSGlobalBudget.from_state(
                    payload["count_budget"],
                    pool_ids=self.uds_budget.pool_ids,
                    rate=self.uds_budget.rate,
                    passes=self.uds_budget.passes,
                    world_size=self.uds_budget.world_size,
                    candidate_batch=self.uds_budget.candidate_batch,
                    selected_per_microbatch=self.uds_budget.selected_per_microbatch,
                    gradient_accumulation_steps=self.uds_budget.gradient_accumulation_steps,
                    configured_global_batch_size=self.uds_budget.configured_global_batch_size,
                    rank=self.uds_budget.rank, sync=self.uds_budget.sync,
                    seed=self.uds_budget.seed,
                    require_complete_candidate_coverage=self.uds_budget.require_complete_candidate_coverage,
                    max_logits_bytes=self.uds_budget.max_logits_bytes,
                    candidate_chunk_rows=self.uds_budget.candidate_chunk_rows)
                if restored.identity() != identity:
                    raise BaselineError(Codes.STALE_CACHE,
                                        "UDS count-budget state identity differs from current config")
                self.uds_budget = restored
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
            count_summary = None
            if self.uds_budget is not None:
                try:
                    count_summary = self.uds_budget.mark_finished()
                except Exception as exc:
                    if rank == 0:
                        from ..common import write_json
                        write_json(Path(self.args.output_dir) / "uds-budget-summary.json", {
                            "schema": "uds-global-count-budget-summary-v1",
                            "status": "incomplete_or_tampered",
                            "error": type(exc).__name__ + ": " + str(exc),
                            "stop_reason": "budget_pass_mismatch",
                            "state": self.uds_budget.state_dict(),
                        })
                    raise
                if rank == 0:
                    from ..common import write_json
                    write_json(Path(self.args.output_dir) / "uds-budget-summary.json", count_summary)
            if rank == 0:
                budget_state = self._uds_state()
                summary_payload = {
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
                }
                if count_summary is not None:
                    summary_payload["count_budget"] = count_summary
                    summary_payload["count_budget_status"] = count_summary.get("stop_reason")
                    summary_payload["selected_exposures"] = count_summary.get("selected_exposures")
                    summary_payload["unique_selected_ids"] = count_summary.get("unique_selected_ids")
                write_json(Path(self.args.output_dir) / "uds-summary.json", summary_payload)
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
