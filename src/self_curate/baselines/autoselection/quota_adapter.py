"""Exact-K quota adapter.

Applied after every recipe materialization and *before* the state vector and
evaluation, so the ranker only ever sees trainable candidates.

Rules (from the protocol):

* IDs outside the pool are rejected, not dropped silently.
* Duplicates are removed preserving first occurrence.
* More than K: deterministic terminal cap.  If the recipe carries a meaningful
  ranking, that ranking wins; otherwise the order is a stable hash of
  (selection_seed, sample_id).
* Fewer than K: ``infeasible_quota``.  Never backfill randomly and keep the
  original method's name.
"""

from __future__ import annotations

from ..common import digest, stable_key
from ..errors import BaselineError, Codes


def _stable_order(ids, seed):
    return sorted(ids, key=lambda sample_id: stable_key(seed, sample_id))


def apply_quota(ids, k, pool_ids, *, ranking=None, seed=0, recipe_name=None):
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "K must be a positive integer", value=repr(k))
    pool = set(pool_ids)
    outside = [i for i in ids if i not in pool]
    if outside:
        raise BaselineError(
            Codes.INVALID_RECIPE,
            "Recipe produced IDs outside the frozen pool",
            count=len(outside),
            example=outside[0],
            recipe=recipe_name,
        )
    deduped, seen = [], set()
    for sample_id in ids:
        if sample_id in seen:
            continue
        seen.add(sample_id)
        deduped.append(sample_id)
    if ranking is not None:
        rank = {sample_id: position for position, sample_id in enumerate(ranking)}
        ordered = sorted(deduped, key=lambda i: (rank.get(i, len(rank)), i))
        rule = "recipe_ranking"
    else:
        ordered = _stable_order(deduped, seed)
        rule = "stable_hash_of_seed_and_id"
    if len(ordered) < k:
        raise BaselineError(
            Codes.INFEASIBLE_QUOTA,
            "Recipe retains fewer than K samples; report the candidate as invalid instead of padding",
            requested=k,
            output=len(ordered),
            recipe=recipe_name,
        )
    selected = ordered[:k]
    return {
        "ids": selected,
        "rule": rule,
        "dropped": len(ordered) - k,
        "duplicates_removed": len(ids) - len(deduped),
        "candidate_hash": digest({"recipe": recipe_name, "ids": ordered}),
        "selection_hash": digest({"recipe": recipe_name, "ids": selected, "rule": rule, "seed": seed}),
        "infeasible": False,
    }
