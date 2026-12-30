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
    def _score_torch(self, array, *, torch, mask_t=None, chunk_size=None):
        if array.ndim != 3:
            raise BaselineError(Codes.INVALID_SCORE, "UDS expects logits of shape (B, T, V)", shape=list(array.shape))
        batch, seq_len, vocab = array.shape
        if batch < 1:
            raise BaselineError(Codes.INVALID_SCORE, "UDS candidate batch is empty", shape=list(array.shape))
        if vocab != self.vocab_size:
            raise BaselineError(Codes.INVALID_SCORE, "Logits vocabulary does not match the configured text vocab",
                                got=vocab, expected=self.vocab_size)
        if mask_t is not None:
            if tuple(mask_t.shape) != (batch, seq_len):
                raise BaselineError(Codes.INVALID_SCORE, "UDS padding mask must match (B, T)",
                                    shape=list(mask_t.shape), logits=list(array.shape))
        if seq_len > self.projector.T:
            raise BaselineError(Codes.INVALID_SCORE,
                                "Sequence is longer than the projector's fixed T; upstream assumes L == max_seq_len",
                                got=seq_len, T=self.projector.T)
        steps = int(chunk_size) if chunk_size else batch
        if steps < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "UDS scoring chunk_size must be positive", value=chunk_size)
        projector = self.projector
        utility_chunks, projected_chunks = [], []
        with torch.no_grad():
            d2 = torch.as_tensor(projector.d2, dtype=torch.float32, device=array.device)
            idx2 = torch.as_tensor(projector.idx2, dtype=torch.long, device=array.device)
            d1 = torch.as_tensor(projector.d1, dtype=torch.float32, device=array.device)
            idx1 = torch.as_tensor(projector.idx1, dtype=torch.long, device=array.device)
            for start in range(0, batch, steps):
                stop = min(batch, start + steps)
                chunk = array[start:stop].detach()
                if mask_t is not None:
                    chunk = chunk.masked_fill(mask_t[start:stop].unsqueeze(-1) == 0, 0.0)
                values = chunk.float()
                utility_t = torch.linalg.svdvals(values).sum(dim=-1)
                if seq_len < projector.T:
                    padded = values.new_zeros((stop - start, projector.T, vocab))
                    padded[:, :seq_len, :] = values
                    values = padded
                transformed = values * d2
                transformed = torch.fft.fft(transformed, dim=-1).real
                transformed = transformed[..., idx2] * projector.scale_r
                transformed = transformed * d1.view(1, projector.T, 1)
                transformed = torch.fft.fft(transformed, dim=1).real
                transformed = transformed[:, idx1, :] * projector.scale_l
                projected_t = transformed.reshape(stop - start, -1)
                utility_chunks.append(utility_t.detach().to(dtype=torch.float64).cpu().numpy())
                projected_chunks.append(projected_t.detach().to(dtype=torch.float32).cpu().numpy())
        utility = np.concatenate(utility_chunks, axis=0)
        projected = np.concatenate(projected_chunks, axis=0)
        return utility, projected

    def _score_numpy(self, array, *, chunk_size=None):
        batch, seq_len, vocab = array.shape
        if batch < 1:
            raise BaselineError(Codes.INVALID_SCORE, "UDS candidate batch is empty", shape=list(array.shape))
        if vocab != self.vocab_size:
            raise BaselineError(Codes.INVALID_SCORE, "Logits vocabulary does not match the configured text vocab",
                                got=vocab, expected=self.vocab_size)
        steps = int(chunk_size) if chunk_size else batch
        if steps < 1:
            raise BaselineError(Codes.INVALID_CONFIG, "UDS scoring chunk_size must be positive", value=chunk_size)
        utility_chunks, projected_chunks = [], []
        for start in range(0, batch, steps):
            stop = min(batch, start + steps)
            rows = array[start:stop]
            utility_chunks.append(np.array([nuclear_norm(rows[i]) for i in range(stop - start)],
                                           dtype=np.float64))
            projected_chunks.append(np.stack([self.projector.project(rows[i])
                                              for i in range(stop - start)]))
        return (np.concatenate(utility_chunks, axis=0),
                np.concatenate(projected_chunks, axis=0))

    def select_indices(self, logits, *, sample_ids=None, step=None, mask=None,
                       k_limit=None, chunk_size=None):
        """Select online rows; ``k_limit`` is the global-budget cap for this rank.

        ``chunk_size`` splits candidate scoring/forward within the same logical
        group, concatenates utility/projection in original order and applies one
        selection/queue update.  It never turns a 10-candidate group into several
        independent small groups.
        """
        try:
            import torch
        except ImportError:  # pragma: no cover - torch is optional for numpy smoke
            torch = None
        if isinstance(k_limit, bool) or (k_limit is not None and
                                         (not isinstance(k_limit, int) or k_limit < 0)):
            raise BaselineError(Codes.INVALID_CONFIG, "UDS k_limit must be a nonnegative integer",
                                value=repr(k_limit))
        if torch is not None and isinstance(logits, torch.Tensor):
            array = logits.detach()
            if array.ndim != 3:
                raise BaselineError(Codes.INVALID_SCORE, "UDS expects logits of shape (B, T, V)", shape=list(array.shape))
            batch, seq_len, vocab = array.shape
            mask_t = None
            if mask is not None:
                if torch.is_tensor(mask):
                    mask_t = mask.detach().to(device=array.device)
                else:
                    mask_t = torch.as_tensor(np.asarray(mask), device=array.device)
                if mask_t.ndim != 2 or tuple(mask_t.shape) != (batch, seq_len):
                    raise BaselineError(Codes.INVALID_SCORE, "UDS padding mask must match (B, T)",
                                        shape=list(mask_t.shape), logits=list(array.shape))
            utility, projected = self._score_torch(array, torch=torch, mask_t=mask_t,
                                                   chunk_size=chunk_size)
        else:
            array = np.asarray(logits, dtype=np.float32)
            if array.ndim != 3:
                raise BaselineError(Codes.INVALID_SCORE, "UDS expects logits of shape (B, T, V)", shape=list(array.shape))
            batch, seq_len, vocab = array.shape
            if batch < 1:
                raise BaselineError(Codes.INVALID_SCORE, "UDS candidate batch is empty", shape=list(array.shape))
            if mask is not None:
                if hasattr(mask, "detach"):
                    mask = mask.detach().to("cpu").numpy()
                mask_array = np.asarray(mask)
                if mask_array.ndim != 2 or mask_array.shape != (batch, seq_len):
                    raise BaselineError(Codes.INVALID_SCORE, "UDS padding mask must match (B, T)",
                                        shape=list(mask_array.shape), logits=list(array.shape))
                array = array.copy()
                array[mask_array == 0] = 0.0
            utility, projected = self._score_numpy(array, chunk_size=chunk_size)
        if tuple(utility.shape) != (batch,) or tuple(projected.shape[0:1]) != (batch,):
            raise BaselineError(Codes.INVALID_SCORE, "UDS scorer output does not match candidate batch",
                                utility=list(utility.shape), projected=list(projected.shape))
        requested = self.k_base if k_limit is None else int(k_limit)
        if requested > batch:
            # Tail microbatch: never add rows; train/select what exists and record shortfall.
            k = batch
            tail = True
        else:
            k = requested
            tail = self.k_base > batch
        sampling = self.start_sampling_step == 0 or (step is not None and step >= self.start_sampling_step)
        base_meta = {"sampling": sampling, "step": step, "candidate_batch": batch,
                     "tail": tail, "chunk_size": chunk_size or batch,
                     "k_limit": k_limit}
        if k == 0:
            # Candidate forward/score is still recorded, but no row updates and
            # the queue is intentionally unchanged.
            meta = {**base_meta, "selected": 0, "sampling": sampling,
                    "selected_indices": [], "selected_ids": [],
                    "utility": utility.tolist(),
                    "diversity": self.queue.mean_distance(projected).astype(np.float64).tolist(),
                    "combined": [], "queue_count": self.queue.count,
                    "budget_zero_selection": True}
            self.selected_history.append({
                "step": step, "selected_indices": [], "selected_ids": [],
                "utility": utility.tolist(), "selected": 0,
                "budget_zero_selection": True, "queue_count": self.queue.count,
            })
            self.steps += 1
            return [], meta
        if not sampling:
            selected = list(range(batch))[:k]
            meta = {**base_meta, "selected": len(selected),
                    "selected_ids": None if sample_ids is None else [sample_ids[i] for i in selected]}
            return selected, meta
        diversity = self.queue.mean_distance(projected).astype(np.float64)
        combined = combined_scores(utility, diversity, self.alpha)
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
                "chunk_size": chunk_size,
                "k_limit": k_limit,
            }
        )
        return selected, {
            **base_meta,
            "selected": k,
            "utility": utility.tolist(),
            "diversity": diversity.tolist(),
            "combined": combined.tolist(),
            "selected_ids": ids,
            "selected_indices": selected,
            "queue_count": self.queue.count,
        }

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
