"""UDS selection decision inside a training step.

The trainer integration has three hard requirements that this class encodes:

1. Candidate forward is ``no_grad``; only the selected rows go through backward.
2. ``k_base`` is an integer in ``(0, candidate_batch]`` and is applied to the
   *candidate microbatch*, which is not the effective update batch
   (``world * k * accumulation`` when lengths are equal).
3. The queue is updated with the projected representation of the **selected**
   samples only, at selection time, exactly like ``compute_top_index``.
"""

from __future__ import annotations

import numpy as np

from ..contracts import Counts
from ..errors import BaselineError, Codes
from ..interfaces import Context
from .queue import ReprQueue
from .scoring import FastJLProjector, combined_scores, nuclear_norm


class UDSSelector:
    method = "uds"
    selection_mode = "online"

    def __init__(
        self,
        *,
        max_seq_len,
        vocab_size,
        queue_size=1024,
        projection_dim1=128,
        projection_dim2=8,
        alpha=2.5e-3,
        k_base=4,
        start_sampling_step=0,
        seed=0,
        candidates_per_step=None,
    ):
        if isinstance(k_base, bool) or not isinstance(k_base, int) or k_base < 1:
            # Upstream annotates k_base as float in one signature; topk needs int.
            raise BaselineError(Codes.INVALID_CONFIG, "UDS k_base must be a positive integer", value=repr(k_base))
        if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "UDS max_seq_len must be a positive integer", value=repr(max_seq_len))
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "UDS vocab_size must be a positive integer", value=repr(vocab_size))
        if not np.isfinite(float(alpha)):
            raise BaselineError(Codes.INVALID_CONFIG, "UDS alpha must be finite", alpha=alpha)
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.alpha = float(alpha)
        self.k_base = int(k_base)
        self.start_sampling_step = int(start_sampling_step)
        self.seed = int(seed)
        self.candidates_per_step = candidates_per_step
        self.projector = FastJLProjector(
            max_seq_len, vocab_size, projection_dim2, projection_dim1, seed=seed
        )
        self.queue = ReprQueue(queue_size, self.projector.dim)
        self.history_count = 0
        self.steps = 0
        self.tail_batches = 0
        self.selected_history = []

    # -- identity ------------------------------------------------------
    def identity(self):
        return {
            "method": self.method,
            "max_seq_len": self.max_seq_len,
            "vocab_size": self.vocab_size,
            "alpha": self.alpha,
            "k_base": self.k_base,
            "start_sampling_step": self.start_sampling_step,
            "queue_size": self.queue.size,
            "projection": self.projector.identity(),
            "seed": self.seed,
            "candidates_per_step": self.candidates_per_step,
        }

    # -- one candidate microbatch --------------------------------------
    def select_indices(self, logits, *, sample_ids=None, step=None, mask=None):
        array = np.asarray(logits, dtype=np.float32)
        if array.ndim != 3:
            raise BaselineError(Codes.INVALID_SCORE, "UDS expects logits of shape (B, T, V)", shape=list(array.shape))
        batch, seq_len, vocab = array.shape
        if mask is not None:
            if hasattr(mask, "detach"):
                mask = mask.detach().to("cpu").numpy()
            mask_array = np.asarray(mask)
            if mask_array.ndim != 2 or mask_array.shape != (batch, seq_len):
                raise BaselineError(
                    Codes.INVALID_SCORE,
                    "UDS padding mask must match (B, T)",
                    shape=list(mask_array.shape),
                    logits=list(array.shape),
                )
            # Right padding is zero already, but masking explicitly makes the
            # scoring independent of the collator and catches left padding.
            array = array.copy()
            array[mask_array == 0] = 0.0
        if vocab != self.vocab_size:
            raise BaselineError(
                Codes.INVALID_SCORE,
                "Logits vocabulary does not match the configured text vocab",
                got=vocab,
                expected=self.vocab_size,
            )
        if self.k_base > batch:
            # Tail microbatch: train every row that exists and record the shortfall.
            k = batch
            tail = True
        else:
            k = self.k_base
            tail = False
        sampling = self.start_sampling_step == 0 or (step is not None and step >= self.start_sampling_step)
        if not sampling:
            return list(range(batch)), {"sampling": False, "step": step, "tail": tail}

        utility = np.array([nuclear_norm(array[i]) for i in range(batch)], dtype=np.float64)
        projected = np.stack([self.projector.project(array[i]) for i in range(batch)])
        diversity = self.queue.mean_distance(projected).astype(np.float64)
        combined = combined_scores(utility, diversity, self.alpha)
        # Upstream torch.topk(sorted=False); the *set* is what matters, so sort by
        # score then index to make replays byte-identical.
        order = sorted(range(batch), key=lambda i: (-combined[i], i))
        selected = order[:k]
        self.queue.push(projected[selected])
        self.history_count += len(selected)
        if tail:
            self.tail_batches += 1
        self.steps += 1
        ids = None if sample_ids is None else [sample_ids[i] for i in selected]
        self.selected_history.append(
            {
                "step": step,
                "selected_indices": selected,
                "selected_ids": ids,
                "utility": utility.tolist(),
                "diversity": diversity.tolist(),
                "combined": combined.tolist(),
                "queue_count": self.queue.count,
            }
        )
        return selected, {
            "sampling": True,
            "step": step,
            "candidate_batch": batch,
            "selected": k,
            "tail": tail,
            "utility": utility.tolist(),
            "diversity": diversity.tolist(),
            "combined": combined.tolist(),
            "selected_ids": ids,
        }

    # -- OnlineSelector ------------------------------------------------
    def score_and_select(self, candidate_batch, model_state, ctx: Context):
        logits = candidate_batch["logits"]
        return self.select_indices(
            logits,
            sample_ids=candidate_batch.get("ids"),
            step=candidate_batch.get("step"),
            mask=candidate_batch.get("mask"),
        )

    def after_update(self, update_stats, ctx: Context) -> None:
        if update_stats is None:
            return
        self.steps = int(update_stats.get("step", self.steps))

    # -- resume --------------------------------------------------------
    def state_dict(self):
        queue_state = self.queue.state_dict()
        queue_state["storage"] = queue_state["storage"].tolist()
        return {
            "identity": self.identity(),
            "queue": queue_state,
            "history_count": self.history_count,
            "steps": self.steps,
            "tail_batches": self.tail_batches,
            "selected_history": self.selected_history,
        }

    def load_state_dict(self, state):
        if state.get("identity") != self.identity():
            raise BaselineError(
                Codes.STALE_CACHE,
                "UDS state belongs to another pool/model/alpha/projection identity",
            )
        queue_state = dict(state["queue"])
        queue_state["storage"] = np.asarray(queue_state["storage"], dtype=np.float32)
        self.queue.load_state_dict(queue_state)
        self.history_count = int(state.get("history_count", 0))
        self.steps = int(state.get("steps", 0))
        self.tail_batches = int(state.get("tail_batches", 0))
        self.selected_history = list(state.get("selected_history", []))
        return self

    # -- accounting ----------------------------------------------------
    def counts(self) -> Counts:
        unique = {sid for row in self.selected_history for sid in (row.get("selected_ids") or [])}
        return Counts(
            candidate_unique_ids=len(unique),
            selected_unique_ids=len(unique),
            trained_unique_ids=len(unique),
            trained_example_presentations=self.history_count,
        )
