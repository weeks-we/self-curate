"""Exact IFD arithmetic, isolated from any model backend.

Upstream (``code_ifd/put_analysis_to_data.py``) computes

    ppl_A_direct    = PPL(answer | nothing)          # whole_text == answer
    ppl_A_condition = PPL(answer | prompt)           # labels masked before the answer
    ifd_ppl         = ppl_A_condition / ppl_A_direct
                    = exp(mean_nll_condition - mean_nll_direct)

and ``select_data.py`` keeps ``ifd_ppl < filter_threash`` then sorts descending.
Both PPLs are token-mean losses, so the ratio is a ratio of geometric means.
Working in log space changes nothing about the ordering but avoids overflow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class IFDResult:
    mean_nll_conditioned: float | None
    mean_nll_direct: float | None
    log_ifd: float | None
    ifd: float | None
    conditioned_tokens: int
    direct_tokens: int
    status: str
    reason: str | None = None

    @property
    def valid(self):
        return self.status == "ok"

    def to_dict(self):
        return {
            "mean_nll_conditioned": self.mean_nll_conditioned,
            "mean_nll_direct": self.mean_nll_direct,
            "log_ifd": self.log_ifd,
            "ifd": self.ifd,
            "conditioned_tokens": self.conditioned_tokens,
            "direct_tokens": self.direct_tokens,
            "status": self.status,
            "reason": self.reason,
        }


def ifd_from_losses(
    sum_nll_conditioned,
    n_conditioned,
    sum_nll_direct,
    n_direct,
    *,
    max_token_count_delta=1,
) -> IFDResult:
    values = (sum_nll_conditioned, n_conditioned, sum_nll_direct, n_direct)
    try:
        finite = all(math.isfinite(float(v)) for v in values)
    except (TypeError, ValueError):
        return IFDResult(None, None, None, None, 0, 0, "invalid", "non_numeric")
    if not finite:
        return IFDResult(None, None, None, None, int(n_conditioned or 0), int(n_direct or 0), "invalid", "non_finite")
    n_conditioned, n_direct = int(n_conditioned), int(n_direct)
    if n_conditioned < 1 or n_direct < 1:
        return IFDResult(None, None, None, None, n_conditioned, n_direct, "invalid", "empty_target_span")
    # Upstream scores the answer under two contexts.  The causal shift makes the
    # unconditional branch lose exactly the first answer token, so a difference
    # of 1 is expected; a larger difference means the branches kept different
    # answer fragments and the ratio is no longer an IFD.
    if abs(n_conditioned - n_direct) > int(max_token_count_delta):
        return IFDResult(None, None, None, None, n_conditioned, n_direct, "invalid", "token_count_mismatch")
    lc = float(sum_nll_conditioned) / n_conditioned
    lu = float(sum_nll_direct) / n_direct
    log_ifd = lc - lu
    if not math.isfinite(log_ifd):
        return IFDResult(lc, lu, None, None, n_conditioned, n_direct, "invalid", "non_finite_ifd")
    if log_ifd > 700:
        return IFDResult(lc, lu, log_ifd, None, n_conditioned, n_direct, "invalid", "ifd_overflow")
    return IFDResult(lc, lu, log_ifd, math.exp(log_ifd), n_conditioned, n_direct, "ok")


def is_eligible(result: IFDResult, threshold: float) -> bool:
    """Upstream: ``isinstance(x, (int, float)) and x < filter_threash``.

    NaN does not satisfy ``<`` and therefore falls out, exactly as upstream.
    """
    return result.valid and result.ifd is not None and result.ifd < threshold


def rank_and_take(rows, k: int):
    """Descending IFD, ties by sample_id; returns (ids, shortfall, eligible_count)."""
    eligible = [r for r in rows if r["eligible"]]
    eligible.sort(key=lambda r: (-r["ifd"], r["sample_id"]))
    ids = [r["sample_id"] for r in eligible[:k]]
    return ids, max(0, k - len(ids)), len(eligible)
