"""Explicit global selected-count budget for online UDS (engineering adaptation).

Upstream UDS selects ``k_base`` rows from each candidate microbatch.  This
module adds a versioned *global selected exposure* gate on top of that mechanism:

* ``N`` is the frozen legal candidate TRAIN pool; ``K = floor(N * rate)`` (or an
  explicit matching ``global_k``).
* Each candidate epoch/pass has an independent budget of exactly ``K`` selected
  exposures.  Candidate shards must cover every frozen ID exactly once and must
  never repeat an ID in the same pass.
* Selection is still online (utility + queue diversity are unchanged); only the
  number of rows a rank may take in a microbatch is capped when the global
  remaining budget is small.  Tail groups and uneven rank shards therefore never
  exceed ``K`` and never require adding research samples to maintain batch 32.
* Per-rank state is checkpointed and restored; identity, counters, selected
  IDs and candidate coverage are checksummed and tampering fails closed.

This is explicitly an engineering budget controller relative to upstream UDS,
not a claim that upstream UDS was unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from decimal import Decimal, InvalidOperation


STATE_SCHEMA = "uds-global-count-budget-state-v1"
PROTOCOL_SCHEMA = "uds-online-count-budget-protocol-v1"
SUMMARY_SCHEMA = "uds-global-count-budget-summary-v1"


class UDSBudgetError(ValueError):
    """Invalid configuration, budget overrun, tampered state or broken shard."""

    def __init__(self, code, message, **details):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = details


def _sha(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _valid_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def parse_rate(value):
    """Parse a strict rate in (0, 1]; reject bool, NaN, zero and >1."""
    if isinstance(value, bool) or value is None:
        raise UDSBudgetError("invalid_rate", "selection rate must be a number in (0,1]", value=repr(value))
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, str):
        try:
            dec = Decimal(value)
        except InvalidOperation as exc:
            raise UDSBudgetError("invalid_rate", "selection rate is not numeric", value=value) from exc
    elif isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise UDSBudgetError("invalid_rate", "selection rate must be finite", value=repr(value))
        dec = Decimal(str(value))
    else:
        raise UDSBudgetError("invalid_rate", "selection rate type invalid", value=repr(value))
    if dec <= 0 or dec > 1:
        raise UDSBudgetError("invalid_rate", "selection rate must be in (0,1]", value=str(value))
    return dec


def resolve_budget(n_candidates, *, rate=None, global_k=None):
    """Return frozen ``K`` and the configured rate.

    ``rate`` is required unless an explicit ``global_k`` is supplied.  When both
    are supplied they must agree with ``floor(N * rate)``; a mismatch is refused
    instead of silently changing the research budget.
    """
    if not _valid_int(n_candidates) or n_candidates < 1:
        raise UDSBudgetError("invalid_pool_size", "N must be a positive integer", value=repr(n_candidates))
    if rate is None and global_k is None:
        raise UDSBudgetError("missing_rate", "either rate or global_k must be configured")
    computed = None
    dec = None
    if rate is not None:
        dec = parse_rate(rate)
        computed = int((Decimal(n_candidates) * dec).to_integral_value(rounding="ROUND_FLOOR"))
    if global_k is not None:
        if not _valid_int(global_k) or global_k < 1 or global_k > n_candidates:
            raise UDSBudgetError("invalid_global_k", "global_k must be an integer in [1,N]",
                                 value=repr(global_k), N=n_candidates)
        if computed is not None and computed != global_k:
            raise UDSBudgetError("rate_k_mismatch", "global_k differs from floor(N*rate)",
                                 rate=str(rate), floor_k=computed, global_k=global_k)
        if computed is None:
            dec = (Decimal(global_k) / Decimal(n_candidates))
        k = int(global_k)
        source = "explicit_global_k" if computed is None else "rate_and_matching_global_k"
    else:
        k = int(computed)
        source = "floor_n_times_rate"
    if k < 1:
        raise UDSBudgetError("empty_global_k", "floor(N*rate) is zero; refusing silent 0/100% fallback",
                            N=n_candidates, rate=str(rate))
    return {"N": n_candidates, "K": k, "rate": str(dec),
            "rate_float": float(dec), "source": source,
            "floor_rule": "floor(N*rate)"}


def candidate_shards(pool_ids, *, world_size, candidate_batch, passes=1):
    """Deterministic per-pass rank candidate groups covering all IDs once.

    IDs are sliced into candidate groups of ``candidate_batch`` and groups are
    assigned round-robin to ranks.  Every pass covers every frozen ID exactly
    once; a short tail group is retained unchanged (never padded with another
    research sample).  DDP batch-count equalization is the caller's job and must
    use an explicitly labelled inert sentinel, never a duplicated research ID.
    """
    if not isinstance(pool_ids, (list, tuple)) or not pool_ids:
        raise UDSBudgetError("invalid_pool_ids", "pool_ids must be a non-empty list")
    if len(set(pool_ids)) != len(pool_ids) or any(not isinstance(x, str) or not x for x in pool_ids):
        raise UDSBudgetError("invalid_pool_ids", "pool_ids must be unique non-empty strings")
    if not _valid_int(world_size) or world_size < 1:
        raise UDSBudgetError("invalid_world_size", "world_size must be positive integer")
    if not _valid_int(candidate_batch) or candidate_batch < 1:
        raise UDSBudgetError("invalid_candidate_batch", "candidate_batch must be positive integer")
    if not _valid_int(passes) or passes < 1:
        raise UDSBudgetError("invalid_passes", "passes must be positive integer")
    chunks = [list(pool_ids[i:i + candidate_batch])
              for i in range(0, len(pool_ids), candidate_batch)]
    per_pass = []
    for pass_index in range(1, passes + 1):
        by_rank = {r: [] for r in range(world_size)}
        # Keep the canonical order in pass 1; subsequent passes use a fixed
        # deterministic rotation of groups so order is auditable but distinct.
        ordered = chunks if pass_index == 1 else chunks[pass_index - 1:] + chunks[:pass_index - 1]
        for chunk_index, chunk in enumerate(ordered):
            by_rank[chunk_index % world_size].append(list(chunk))
        flat = [item for r in range(world_size) for group in by_rank[r] for item in group]
        if len(flat) != len(pool_ids) or set(flat) != set(pool_ids):
            raise UDSBudgetError("shard_coverage_error", "candidate shards lost or duplicated IDs",
                                 pass_index=pass_index)
        per_pass.append({
            "pass_index": pass_index,
            "ranks": {str(r): by_rank[r] for r in range(world_size)},
            "rank_group_counts": {str(r): len(by_rank[r]) for r in range(world_size)},
            "rank_candidate_counts": {str(r): sum(len(g) for g in by_rank[r]) for r in range(world_size)},
            "max_groups": max(len(by_rank[r]) for r in range(world_size)),
            "tail_groups": {str(r): (len(by_rank[r][-1]) if by_rank[r] else 0)
                            for r in range(world_size)},
            "unique_candidate_count": len(flat),
        })
    payload = {"schema": "uds-candidate-shards-v1", "pool_ids_sha256": _sha(list(pool_ids)),
               "N": len(pool_ids), "world_size": world_size,
               "candidate_batch": candidate_batch, "passes": passes, "passes_data": per_pass}
    payload["shards_hash"] = _sha(payload)
    return payload


def allocate_rank_caps(active_candidate_counts, *, headroom, per_rank_max):
    """Deterministic cap allocation respecting tail sizes and global headroom."""
    if not _valid_int(headroom) or headroom < 0:
        raise UDSBudgetError("invalid_headroom", "headroom must be nonnegative")
    if not _valid_int(per_rank_max) or per_rank_max < 1:
        raise UDSBudgetError("invalid_selected_per_microbatch", "selected_per_microbatch must be positive")
    caps = {r: 0 for r in active_candidate_counts}
    remaining = int(headroom)
    # Rank-ascending round-robin gives every active rank at most one extra row
    # when headroom is not divisible by the number of active ranks.
    while remaining > 0:
        progressed = False
        for r in sorted(active_candidate_counts):
            capacity = min(per_rank_max, int(active_candidate_counts[r]))
            if caps[r] < capacity and remaining > 0:
                caps[r] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return caps


class LocalSyncView:
    """Single-rank sync view used when torch.distributed is not initialized."""

    def __init__(self, rank=0, world_size=1):
        self.rank = int(rank)
        self.world_size = int(world_size)

    def all_gather_object(self, value):
        if self.world_size != 1:
            raise UDSBudgetError("missing_distributed_sync",
                                 "multi-rank budget needs an explicit sync group")
        return [value]


class TorchDistributedSync:
    """Real DDP sync adapter; requires torch.distributed to be initialized."""

    def __init__(self):
        import torch
        import torch.distributed as dist
        if not dist.is_available() or not dist.is_initialized():
            raise UDSBudgetError("distributed_not_initialized", "torch.distributed is not initialized")
        self.rank = int(dist.get_rank())
        self.world_size = int(dist.get_world_size())
        self.torch = torch
        self.dist = dist

    def all_gather_object(self, value):
        gathered = [None] * self.world_size
        self.dist.all_gather_object(gathered, value)
        return gathered


class UDSGlobalBudget:
    """Per-rank global selected-count controller (explicit engineering gate)."""

    def __init__(self, *, pool_ids, rate=None, global_k=None, passes, world_size,
                 candidate_batch, selected_per_microbatch,
                 gradient_accumulation_steps, configured_global_batch_size=32,
                 rank=0, sync=None, seed=42, require_complete_candidate_coverage=True,
                 max_logits_bytes=None, candidate_chunk_rows=None):
        info = resolve_budget(len(pool_ids), rate=rate, global_k=global_k)
        if not _valid_int(passes) or passes < 1:
            raise UDSBudgetError("invalid_passes", "passes must be positive integer")
        for name, value in (("selected_per_microbatch", selected_per_microbatch),
                            ("gradient_accumulation_steps", gradient_accumulation_steps),
                            ("candidate_batch", candidate_batch)):
            if not _valid_int(value) or value < 1:
                raise UDSBudgetError("invalid_geometry", f"{name} must be positive integer",
                                     value=repr(value))
        if selected_per_microbatch > candidate_batch:
            raise UDSBudgetError("invalid_geometry", "selected_per_microbatch cannot exceed candidate_batch")
        if not _valid_int(world_size) or world_size < 1:
            raise UDSBudgetError("invalid_world_size", "world_size must be positive integer")
        if (world_size * selected_per_microbatch * gradient_accumulation_steps
                != int(configured_global_batch_size)):
            raise UDSBudgetError("geometry_mismatch",
                                 "world*selected*accumulation must equal configured global batch",
                                 world_size=world_size,
                                 selected_per_microbatch=selected_per_microbatch,
                                 gradient_accumulation_steps=gradient_accumulation_steps,
                                 configured_global_batch_size=configured_global_batch_size)
        if not _valid_int(rank) or not 0 <= rank < world_size:
            raise UDSBudgetError("invalid_rank", "rank outside world_size", rank=repr(rank))
        if len(set(pool_ids)) != len(pool_ids):
            raise UDSBudgetError("invalid_pool_ids", "pool_ids must be unique")
        self.pool_ids = list(pool_ids)
        self.pool_sha256 = _sha(self.pool_ids)
        self.N = info["N"]
        self.K = info["K"]
        self.rate = info["rate"]
        self.rate_source = info["source"]
        self.floor_rule = info["floor_rule"]
        self.passes = int(passes)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.candidate_batch = int(candidate_batch)
        self.selected_per_microbatch = int(selected_per_microbatch)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.configured_global_batch_size = int(configured_global_batch_size)
        self.seed = int(seed)
        self.require_complete_candidate_coverage = bool(require_complete_candidate_coverage)
        self.max_logits_bytes = max_logits_bytes
        self.candidate_chunk_rows = candidate_chunk_rows
        self.shards = candidate_shards(self.pool_ids, world_size=self.world_size,
                                       candidate_batch=self.candidate_batch,
                                       passes=self.passes)
        self.sync = sync or LocalSyncView(rank=self.rank, world_size=self.world_size)
        if int(getattr(self.sync, "world_size", self.world_size)) != self.world_size:
            raise UDSBudgetError("sync_world_mismatch", "sync world size differs from budget")
        if int(getattr(self.sync, "rank", self.rank)) != self.rank:
            raise UDSBudgetError("sync_rank_mismatch", "sync rank differs from budget")
        # shared state replicated by collective gathers
        self.pass_index = 0
        self.completed_passes = 0
        self.pass_status = {}
        self.selected_by_pass = {}
        self.selected_by_rank_pass = {}
        self.candidate_rows_by_rank_pass = {}
        self.tokens_by_rank_pass = {}
        self.selected_ids_by_pass = {}
        self.candidate_seen_by_pass = {}
        # local diagnostics
        self.extra_forward_steps = 0
        self.extra_forward_candidate_rows = 0
        self.communication_sync_steps = 0
        self.tail_groups = 0
        self.rank_tail_steps = 0
        self.no_candidate_steps = 0
        self.stop_reason = "not_started"
        self.finished = False
        # step scratch (local)
        self._pending = None

    # -- identity/state ------------------------------------------------
    def identity(self):
        payload = {
            "schema": PROTOCOL_SCHEMA,
            "method": "uds",
            "adaptation": "engineering_global_selected_count_gate_relative_to_upstream_uds",
            "pool_sha256": self.pool_sha256,
            "N": self.N,
            "K_per_pass": self.K,
            "rate": self.rate,
            "rate_source": self.rate_source,
            "floor_rule": self.floor_rule,
            "passes": self.passes,
            "world_size": self.world_size,
            "rank": self.rank,
            "candidate_batch": self.candidate_batch,
            "selected_per_microbatch": self.selected_per_microbatch,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "configured_global_batch_size": self.configured_global_batch_size,
            "effective_update_batch": self.world_size * self.selected_per_microbatch * self.gradient_accumulation_steps,
            "candidate_batch_is_not_update_batch": True,
            "seed": self.seed,
            "require_complete_candidate_coverage": self.require_complete_candidate_coverage,
            "shards_hash": self.shards["shards_hash"],
            "max_logits_bytes": self.max_logits_bytes,
            "candidate_chunk_rows": self.candidate_chunk_rows,
        }
        return payload

    @property
    def identity_hash(self):
        return _sha(self.identity())

    def _new_pass(self, pass_index):
        if not _valid_int(pass_index) or pass_index != self.pass_index + 1 or pass_index > self.passes:
            raise UDSBudgetError("invalid_pass_transition", "pass must advance by exactly one",
                                 current=self.pass_index, requested=pass_index, passes=self.passes)
        if self.pass_index > 0:
            self._finish_current_pass()
        self.pass_index = int(pass_index)
        self.selected_by_pass.setdefault(self.pass_index, 0)
        self.selected_by_rank_pass.setdefault(self.pass_index, {str(r): 0 for r in range(self.world_size)})
        self.candidate_rows_by_rank_pass.setdefault(self.pass_index, {str(r): 0 for r in range(self.world_size)})
        self.tokens_by_rank_pass.setdefault(self.pass_index, {str(r): 0 for r in range(self.world_size)})
        self.selected_ids_by_pass.setdefault(self.pass_index, [])
        self.candidate_seen_by_pass.setdefault(self.pass_index, [])
        self.pass_status.setdefault(self.pass_index, "in_progress")

    def _finish_current_pass(self):
        p = self.pass_index
        if self.pass_status.get(p) == "completed_exact_K":
            return
        selected = int(self.selected_by_pass.get(p, 0))
        if selected != self.K:
            raise UDSBudgetError("pass_budget_mismatch",
                                 "pass ended without exactly K selected exposures",
                                 pass_index=p, selected=selected, K=self.K,
                                 stop_reason="underfill_or_overrun_before_pass_end")
        if self.require_complete_candidate_coverage:
            seen = set(self.candidate_seen_by_pass.get(p, []))
            if seen != set(self.pool_ids):
                raise UDSBudgetError("candidate_coverage_incomplete",
                                     "pass did not cover every frozen candidate exactly once",
                                     pass_index=p, missing=len(set(self.pool_ids) - seen),
                                     extra=len(seen - set(self.pool_ids)))
        self.pass_status[p] = "completed_exact_K"
        self.completed_passes += 1
        if self.completed_passes == self.passes:
            self.finished = True
            self.stop_reason = "completed_all_passes_exact_global_K"

    def prepare_step(self, pass_index, step, candidate_ids):
        """Collectively allocate this rank's selection cap for one microbatch.

        ``candidate_ids`` contains only real research IDs on this rank.  Empty
        list means an inert DDP tail/sentinel step (no sample is added).
        """
        if self.finished:
            raise UDSBudgetError("already_finished", "budget pass sequence already finished")
        if not _valid_int(step) or step < 0:
            raise UDSBudgetError("invalid_step", "step must be nonnegative integer")
        if pass_index != self.pass_index:
            if self.pass_index == 0 or pass_index == self.pass_index + 1:
                self._new_pass(pass_index)
            else:
                raise UDSBudgetError("invalid_pass_transition", "unexpected pass index",
                                     current=self.pass_index, requested=pass_index)
        if not isinstance(candidate_ids, (list, tuple)):
            raise UDSBudgetError("invalid_candidate_ids", "candidate_ids must be a list")
        ids = list(candidate_ids)
        if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
            raise UDSBudgetError("invalid_candidate_ids", "candidate IDs must be unique non-empty strings")
        if len(ids) > self.candidate_batch:
            raise UDSBudgetError("candidate_group_too_large", "candidate group exceeds candidate_batch",
                                 got=len(ids), limit=self.candidate_batch)
        unknown = [x for x in ids if x not in set(self.pool_ids)]
        if unknown:
            raise UDSBudgetError("unknown_candidate_id", "candidate ID is not in frozen pool",
                                 sample=unknown[:3])
        local = {"rank": self.rank, "pass_index": self.pass_index, "step": int(step),
                 "candidate_ids": ids, "has_candidates": bool(ids)}
        gathered = self.sync.all_gather_object(local)
        if len(gathered) != self.world_size or any(x is None for x in gathered):
            raise UDSBudgetError("sync_failure", "incomplete collective gather")
        if any(int(row["pass_index"]) != self.pass_index for row in gathered):
            raise UDSBudgetError("rank_pass_mismatch", "ranks disagree on pass index")
        if any(int(row["step"]) != int(step) for row in gathered):
            raise UDSBudgetError("rank_step_mismatch", "ranks disagree on step")
        # Global duplicate candidate detection across ranks and across time.
        prior = set(self.candidate_seen_by_pass.get(self.pass_index, []))
        incoming = [cid for row in gathered for cid in row["candidate_ids"]]
        if len(set(incoming)) != len(incoming):
            raise UDSBudgetError("candidate_duplicate_in_pass",
                                 "candidate ID repeated in one microbatch across ranks")
        repeated = sorted(set(incoming) & prior)
        if repeated:
            raise UDSBudgetError("candidate_duplicate_in_pass",
                                 "candidate ID repeated in the same pass",
                                 pass_index=self.pass_index, sample=repeated[:3])
        counts = {int(row["rank"]): len(row["candidate_ids"]) for row in gathered}
        headroom = self.K - int(self.selected_by_pass[self.pass_index])
        if headroom < 0:
            raise UDSBudgetError("budget_overrun_state", "selected count already exceeds K")
        caps = allocate_rank_caps(counts, headroom=headroom,
                                  per_rank_max=self.selected_per_microbatch)
        self._pending = {"pass_index": self.pass_index, "step": int(step),
                         "candidate_ids": ids, "caps": caps, "gathered": gathered}
        return {
            "pass_index": self.pass_index,
            "step": int(step),
            "rank": self.rank,
            "rank_cap": caps[self.rank],
            "headroom_before": headroom,
            "global_selected_before": int(self.selected_by_pass[self.pass_index]),
            "candidate_count": len(ids),
            "active_ranks": sorted(r for r, c in counts.items() if c > 0),
            "rank_candidate_counts": {str(r): c for r, c in counts.items()},
            "tail": 0 < len(ids) < self.selected_per_microbatch or
                    (bool(ids) and len(ids) < self.candidate_batch),
            "inert_sentinel_step": not ids,
        }

    def commit_step(self, *, selected_ids, selected_tokens=0, rank_cap=None):
        """Collectively commit selected rows and update global counters."""
        if self._pending is None:
            raise UDSBudgetError("no_pending_step", "prepare_step must be called first")
        pending = self._pending
        self._pending = None
        if rank_cap is not None and int(rank_cap) != int(pending["caps"][self.rank]):
            raise UDSBudgetError("cap_changed", "rank cap differs from prepared allocation")
        ids = list(selected_ids or [])
        candidate_ids = pending["candidate_ids"]
        cap = int(pending["caps"][self.rank])
        if len(ids) > cap:
            raise UDSBudgetError("selection_exceeds_cap", "selected more rows than rank cap",
                                 selected=len(ids), cap=cap)
        if len(set(ids)) != len(ids):
            raise UDSBudgetError("duplicate_selected_id", "selected IDs repeat inside allocation")
        if any(x not in set(candidate_ids) for x in ids):
            raise UDSBudgetError("selected_not_candidate", "selected ID not in candidate group")
        expected = min(cap, len(candidate_ids))
        if len(ids) != expected:
            raise UDSBudgetError("selection_count_mismatch",
                                 "selector must take min(rank_cap, candidate_count) rows",
                                 selected=len(ids), expected=expected, cap=cap,
                                 candidate_count=len(candidate_ids))
        if not _valid_int(int(selected_tokens)) or int(selected_tokens) < 0:
            raise UDSBudgetError("invalid_tokens", "selected_tokens must be nonnegative int")
        local = {"rank": self.rank, "pass_index": self.pass_index, "step": pending["step"],
                 "candidate_ids": candidate_ids, "selected_ids": ids,
                 "selected_tokens": int(selected_tokens)}
        gathered = self.sync.all_gather_object(local)
        if len(gathered) != self.world_size or any(x is None for x in gathered):
            raise UDSBudgetError("sync_failure", "incomplete commit gather")
        p = self.pass_index
        # candidate duplicate check against global prior + current gather
        prior = set(self.candidate_seen_by_pass.get(p, []))
        all_candidates = [cid for row in gathered for cid in row["candidate_ids"]]
        if len(set(all_candidates)) != len(all_candidates) or set(all_candidates) & prior:
            raise UDSBudgetError("candidate_duplicate_in_pass", "duplicate candidate committed")
        all_selected = [cid for row in gathered for cid in row["selected_ids"]]
        if len(set(all_selected)) != len(all_selected):
            raise UDSBudgetError("duplicate_selected_id", "same ID selected twice in one pass across ranks")
        existing_selected = set(self.selected_ids_by_pass.get(p, []))
        if set(all_selected) & existing_selected:
            raise UDSBudgetError("duplicate_selected_id", "selected ID already selected earlier in this pass")
        new_total = int(self.selected_by_pass.get(p, 0)) + len(all_selected)
        if new_total > self.K:
            raise UDSBudgetError("budget_overrun", "global selected count would exceed K",
                                 pass_index=p, new_total=new_total, K=self.K)
        # Replicate exact global bookkeeping from gathered rank deltas.
        for row in gathered:
            r = str(int(row["rank"]))
            self.selected_by_rank_pass[p][r] = self.selected_by_rank_pass[p].get(r, 0) + len(row["selected_ids"])
            self.candidate_rows_by_rank_pass[p][r] = self.candidate_rows_by_rank_pass[p].get(r, 0) + len(row["candidate_ids"])
            self.tokens_by_rank_pass[p][r] = self.tokens_by_rank_pass[p].get(r, 0) + int(row["selected_tokens"])
        self.selected_by_pass[p] = new_total
        self.selected_ids_by_pass[p] = sorted(existing_selected | set(all_selected))
        self.candidate_seen_by_pass[p] = sorted(prior | set(all_candidates))
        if local["candidate_ids"] or any(row["candidate_ids"] for row in gathered):
            self.extra_forward_steps += 1
            self.extra_forward_candidate_rows += len(candidate_ids)
        self.communication_sync_steps += 1
        if any(not row["candidate_ids"] for row in gathered):
            self.no_candidate_steps += 1
        if any(0 < len(row["candidate_ids"]) < self.selected_per_microbatch
               for row in gathered):
            self.rank_tail_steps += 1
        if any(0 < len(row["candidate_ids"]) < self.candidate_batch
               for row in gathered):
            self.tail_groups += 1
        return {"pass_index": p, "global_selected": new_total, "K": self.K,
                "exhausted": new_total == self.K,
                "remaining": self.K - new_total,
                "selected_this_rank": len(ids),
                "candidate_rows_this_rank": len(candidate_ids)}

    def finish_pass(self, pass_index=None):
        if pass_index is not None and pass_index != self.pass_index:
            if pass_index == self.pass_index - 1 and self.completed_passes >= pass_index:
                return {"pass_index": pass_index, "status": self.pass_status.get(pass_index)}
            raise UDSBudgetError("invalid_pass_finish", "pass index does not match current pass",
                                 current=self.pass_index, requested=pass_index)
        self._finish_current_pass()
        return {"pass_index": self.pass_index,
                "status": self.pass_status.get(self.pass_index),
                "selected": self.selected_by_pass.get(self.pass_index),
                "K": self.K}

    def mark_finished(self):
        if self.pass_index:
            if not self.finished:
                if int(self.selected_by_pass.get(self.pass_index, 0)) != self.K:
                    # Final pass may be explicitly closed only when exact K.
                    raise UDSBudgetError("pass_budget_mismatch", "final pass selected count differs from K",
                                         selected=self.selected_by_pass.get(self.pass_index, 0), K=self.K)
                if self.require_complete_candidate_coverage:
                    seen = set(self.candidate_seen_by_pass.get(self.pass_index, []))
                    if seen != set(self.pool_ids):
                        raise UDSBudgetError("candidate_coverage_incomplete",
                                             "final pass candidate coverage incomplete",
                                             missing=len(set(self.pool_ids) - seen))
                self.pass_status[self.pass_index] = "completed_exact_K"
                self.completed_passes = max(self.completed_passes, self.pass_index)
                if self.completed_passes == self.passes:
                    self.finished = True
                    self.stop_reason = "completed_all_passes_exact_global_K"
        return self.summary()

    def state_dict(self):
        body = {
            "schema": STATE_SCHEMA,
            "identity": self.identity(),
            "identity_hash": self.identity_hash,
            "pass_index": self.pass_index,
            "completed_passes": self.completed_passes,
            "pass_status": self.pass_status,
            "selected_by_pass": self.selected_by_pass,
            "selected_by_rank_pass": self.selected_by_rank_pass,
            "candidate_rows_by_rank_pass": self.candidate_rows_by_rank_pass,
            "tokens_by_rank_pass": self.tokens_by_rank_pass,
            "selected_ids_by_pass": self.selected_ids_by_pass,
            "candidate_seen_by_pass": self.candidate_seen_by_pass,
            "extra_forward_steps": self.extra_forward_steps,
            "extra_forward_candidate_rows": self.extra_forward_candidate_rows,
            "communication_sync_steps": self.communication_sync_steps,
            "tail_groups": self.tail_groups,
            "rank_tail_steps": self.rank_tail_steps,
            "no_candidate_steps": self.no_candidate_steps,
            "stop_reason": self.stop_reason,
            "finished": self.finished,
        }
        # Normalize keys to JSON strings so state_hash is reproducible after
        # JSON checkpoint round-trips (integer pass keys become strings).
        body = json.loads(json.dumps(body, ensure_ascii=False))
        body["state_hash"] = _sha(body)
        return body

    @classmethod
    def from_state(cls, state, *, pool_ids, rate=None, global_k=None, passes, world_size,
                   candidate_batch, selected_per_microbatch, gradient_accumulation_steps,
                   configured_global_batch_size=32, rank=0, sync=None, seed=42,
                   require_complete_candidate_coverage=True, max_logits_bytes=None,
                   candidate_chunk_rows=None):
        if not isinstance(state, dict) or state.get("schema") != STATE_SCHEMA:
            raise UDSBudgetError("invalid_state_schema", "unsupported UDS budget state schema")
        expected_hash = _sha({k: v for k, v in state.items() if k != "state_hash"})
        if state.get("state_hash") != expected_hash:
            raise UDSBudgetError("state_tampered", "UDS budget state checksum mismatch")
        obj = cls(pool_ids=pool_ids, rate=rate, global_k=global_k, passes=passes,
                  world_size=world_size, candidate_batch=candidate_batch,
                  selected_per_microbatch=selected_per_microbatch,
                  gradient_accumulation_steps=gradient_accumulation_steps,
                  configured_global_batch_size=configured_global_batch_size,
                  rank=rank, sync=sync, seed=seed,
                  require_complete_candidate_coverage=require_complete_candidate_coverage,
                  max_logits_bytes=max_logits_bytes, candidate_chunk_rows=candidate_chunk_rows)
        if state.get("identity") != obj.identity() or state.get("identity_hash") != obj.identity_hash:
            raise UDSBudgetError("state_identity_mismatch",
                                 "UDS budget checkpoint belongs to another pool/config/rank")
        # structural validation of counters/IDs/coverage
        for key in ("selected_by_pass", "selected_ids_by_pass", "candidate_seen_by_pass"):
            if not isinstance(state.get(key), dict):
                raise UDSBudgetError("state_corrupt", f"missing map {key}")
        pcur = int(state.get("pass_index", 0))
        if pcur < 0 or pcur > passes or int(state.get("completed_passes", 0)) > pcur:
            raise UDSBudgetError("state_corrupt", "invalid pass counters")
        for p, ids in state.get("selected_ids_by_pass", {}).items():
            if not isinstance(ids, list) or len(set(ids)) != len(ids) or any(x not in set(pool_ids) for x in ids):
                raise UDSBudgetError("state_corrupt", "invalid selected ID history")
            if int(state.get("selected_by_pass", {}).get(p, -1)) != len(ids):
                raise UDSBudgetError("state_corrupt", "selected count differs from selected IDs")
            if int(state.get("selected_by_pass", {}).get(p, -1)) > obj.K:
                raise UDSBudgetError("budget_overrun_state", "restored selected count exceeds K")
        for p, seen in state.get("candidate_seen_by_pass", {}).items():
            if not isinstance(seen, list) or len(set(seen)) != len(seen) or any(x not in set(pool_ids) for x in seen):
                raise UDSBudgetError("state_corrupt", "invalid candidate coverage history")
        if state.get("finished") and int(state.get("completed_passes", 0)) != passes:
            raise UDSBudgetError("state_corrupt", "finished state did not complete all passes")
        for key in ("pass_status", "selected_by_pass", "selected_ids_by_pass",
                    "candidate_seen_by_pass"):
            setattr(obj, key, {int(p): v for p, v in state.get(key, {}).items()})
        for key in ("selected_by_rank_pass", "candidate_rows_by_rank_pass",
                    "tokens_by_rank_pass"):
            setattr(obj, key, {int(p): {str(r): int(v) for r, v in row.items()}
                               for p, row in state.get(key, {}).items()})
        for key in ("pass_index", "completed_passes", "extra_forward_steps",
                    "extra_forward_candidate_rows", "communication_sync_steps",
                    "tail_groups", "rank_tail_steps", "no_candidate_steps",
                    "stop_reason", "finished"):
            setattr(obj, key, state.get(key))
        return obj

    def summary(self):
        passes = []
        for p in range(1, self.pass_index + 1):
            selected = int(self.selected_by_pass.get(p, 0))
            seen = set(self.candidate_seen_by_pass.get(p, []))
            missing = sorted(set(self.pool_ids) - seen)
            extra = sorted(seen - set(self.pool_ids))
            selected_ids = list(self.selected_ids_by_pass.get(p, []))
            passes.append({
                "pass_index": p,
                "target_K": self.K,
                "selected_exposures": selected,
                "boundary_error": selected - self.K,
                "unique_selected_ids": selected_ids,
                "unique_selected_count": len(selected_ids),
                "candidate_rows": int(sum(self.candidate_rows_by_rank_pass.get(p, {}).values())),
                "candidate_coverage": {
                    "expected_unique": self.N,
                    "seen_unique": len(seen),
                    "missing_count": len(missing),
                    "duplicate_or_extra_count": len(extra),
                    "complete": (not missing and not extra) if self.require_complete_candidate_coverage else None,
                    "missing_sample": missing[:5],
                    "extra_sample": extra[:5],
                },
                "selected_by_rank": {str(r): int(self.selected_by_rank_pass.get(p, {}).get(str(r), 0))
                                     for r in range(self.world_size)},
                "candidate_rows_by_rank": {str(r): int(self.candidate_rows_by_rank_pass.get(p, {}).get(str(r), 0))
                                           for r in range(self.world_size)},
                "response_tokens_by_rank": {str(r): int(self.tokens_by_rank_pass.get(p, {}).get(str(r), 0))
                                            for r in range(self.world_size)},
                "selected_response_tokens": int(sum(self.tokens_by_rank_pass.get(p, {}).values())),
                "status": self.pass_status.get(p, "in_progress"),
            })
        all_selected_ids = sorted({sid for row in passes for sid in row["unique_selected_ids"]})
        total_exposures = sum(row["selected_exposures"] for row in passes)
        total_tokens = sum(row["selected_response_tokens"] for row in passes)
        total_candidate_rows = sum(row["candidate_rows"] for row in passes)
        return {
            "schema": SUMMARY_SCHEMA,
            "protocol": self.identity(),
            "identity_hash": self.identity_hash,
            "N": self.N,
            "rate": self.rate,
            "global_K_per_pass": self.K,
            "passes_expected": self.passes,
            "passes_completed": self.completed_passes,
            "current_pass": self.pass_index,
            "finished": self.finished,
            "stop_reason": self.stop_reason,
            "passed_exact_global_K": bool(self.finished and all(
                row["boundary_error"] == 0 for row in passes)),
            "selected_exposures": total_exposures,
            "target_exposures": self.K * self.passes,
            "boundary_error_total": total_exposures - self.K * self.passes,
            "unique_selected_ids": all_selected_ids,
            "unique_selected_id_count": len(all_selected_ids),
            "unique_id_union_note": (
                "Unique ID union across passes is reported as measured; Math two-pass online "
                "selection may select different IDs in each pass and is not claimed identical "
                "to a static K subset."),
            "candidate_rows": total_candidate_rows,
            "planned_candidate_rows": self.N * self.passes,
            "response_tokens": total_tokens,
            "selected_response_tokens": total_tokens,
            "tokens_per_selected_exposure": (total_tokens / total_exposures) if total_exposures else None,
            "extra_forward": {
                "candidate_forward_steps": self.extra_forward_steps,
                "candidate_forward_examples": self.extra_forward_candidate_rows,
                "selected_backward_examples": total_exposures,
                "extra_forward_examples_per_selected_exposure": (
                    self.extra_forward_candidate_rows / total_exposures if total_exposures else None),
                "communication_sync_steps": self.communication_sync_steps,
                "note": "candidate no_grad forward is upstream UDS mechanics; extra_forward_examples "
                        "counts all candidate rows passed through no_grad scoring, not only selected rows.",
            },
            "gpu_cost": {
                "controller_measured_wall_seconds": None,
                "gpu_hours": None,
                "status": "not_measured_by_controller; use training-cost receipt for measured wall/GPU cost",
                "cost_scope": "online_branch_incremental_only",
            },
            "tail": {
                "tail_groups_total": self.tail_groups,
                "rank_tail_steps": self.rank_tail_steps,
                "no_candidate_inert_steps": self.no_candidate_steps,
                "policy": "retain short tail; never add research samples to restore batch 32; "
                          "inert sentinel/zero-loss rank steps are not candidate rows and never counted as exposure",
            },
            "per_pass": passes,
            "per_epoch": passes,
        }

    def checkpoint_receipt(self, *, epoch, global_step):
        summary = self.summary()
        return {
            "schema": "uds-budget-checkpoint-receipt-v1",
            "epoch": int(epoch),
            "global_step": int(global_step),
            "identity_hash": self.identity_hash,
            "state_hash": self.state_dict()["state_hash"],
            "pass_index": self.pass_index,
            "selected_by_pass": dict(self.selected_by_pass),
            "K_per_pass": self.K,
            "finished": self.finished,
            "stop_reason": self.stop_reason,
        }


def build_shard_fixture(pool_ids, *, world_size, candidate_batch, passes):
    """Convenience wrapper used by tests and formal plan receipts."""
    return candidate_shards(pool_ids, world_size=world_size,
                            candidate_batch=candidate_batch, passes=passes)


def rank_work_plan(shards, pass_index=1):
    """Return equal-length microbatches per rank with explicit sentinel padding.

    The returned list rows are ``{"ids": [...], "sentinel": bool}`` groups.  A
    short tail group is retained, not padded with research IDs.  Ranks with
    fewer groups receive explicitly labelled inert sentinel groups so DDP runs
    the same number of microbatch calls; sentinels carry no sample/ID.
    """
    data = shards["passes_data"][pass_index - 1]
    ranks = {int(r): [list(g) for g in groups] for r, groups in data["ranks"].items()}
    max_groups = max(len(v) for v in ranks.values())
    plan = {}
    for r, groups in ranks.items():
        rows = []
        for i in range(max_groups):
            if i < len(groups):
                rows.append({"ids": groups[i], "sentinel": False})
            else:
                rows.append({"ids": [], "sentinel": True})
        plan[r] = rows
    return {"pass_index": pass_index, "max_groups": max_groups, "ranks": plan}
