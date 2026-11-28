"""The Superfiltering selector: score the whole pool once, filter, take K.

Only the *scorer* is pluggable.  Prompt construction and the eligibility rule are
fixed here so that a proxy model cannot silently change the algorithm.
"""

from __future__ import annotations

from ..contracts import Counts, ScoreTable
from ..errors import BaselineError, Codes
from ..interfaces import StaticSelection
from .ifd import ifd_from_losses, is_eligible, rank_and_take

PROMPT_TEMPLATES = ("pool_user", "upstream_prompt_newline")
DIRECT_SPAN_POLICIES = ("full_answer", "upstream_window")


class SuperfilteringSelector:
    method = "superfiltering"
    selection_mode = "static"

    def __init__(
        self,
        scorer,
        threshold=1.0,
        *,
        prompt_template="pool_user",
        direct_span_policy="full_answer",
        max_proxy_length=None,
        max_token_count_delta=1,
        scorer_identity=None,
    ):
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not (0 < float(threshold) < float("inf")):
            raise BaselineError(Codes.INVALID_CONFIG, "IFD threshold must be a positive finite number", value=repr(threshold))
        if prompt_template not in PROMPT_TEMPLATES:
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown prompt template", value=prompt_template)
        if direct_span_policy not in DIRECT_SPAN_POLICIES:
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown direct-span policy", value=direct_span_policy)
        if isinstance(max_token_count_delta, bool) or not isinstance(max_token_count_delta, int) or max_token_count_delta < 0:
            raise BaselineError(Codes.INVALID_CONFIG, "max_token_count_delta must be a nonnegative int")
        self.scorer = scorer
        self.threshold = float(threshold)
        self.prompt_template = prompt_template
        self.direct_span_policy = direct_span_policy
        self.max_proxy_length = max_proxy_length
        self.max_token_count_delta = max_token_count_delta
        self.scorer_identity = scorer_identity or getattr(scorer, "identity", None) or {}

    # -- text views ----------------------------------------------------
    def _prompt_text(self, example) -> str:
        if self.prompt_template == "pool_user":
            # The student's real prompt.  This is a documented transfer change:
            # upstream wraps Alpaca instruction/input fields in its own template.
            return example.prompt
        # The pool stores one user string, not Alpaca instruction+input fields,
        # so the upstream "{instruction}\n{input}\n" template can only be
        # approximated by the upstream trailing newline.
        return example.prompt + "\n"

    def _direct_text(self, example) -> str:
        return example.answer

    def _windows(self, example):
        """Per-branch proxy windows.

        ``full_answer`` scores the complete answer in both branches (transferred
        default).  ``upstream_window`` reproduces the upstream
        ``max_length - instruct_len + 1`` window for the unconditional branch,
        which drops the answer tail when the prompt is long.
        """
        limit = self.max_proxy_length or getattr(self.scorer, "max_length", None)
        if limit is None or self.direct_span_policy == "full_answer":
            return limit, limit
        counter = getattr(self.scorer, "count_tokens", None)
        if not callable(counter):
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "upstream_window needs scorer.count_tokens to size the direct branch",
            )
        prompt_tokens = int(counter(self._prompt_text(example)))
        return limit, max(8, int(limit) - prompt_tokens + 1)

    # -- interface -----------------------------------------------------
    def prepare(self, ctx):
        if not callable(getattr(self.scorer, "nll", None)):
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "IFD scorer must expose nll(prompt, response, conditioned=True/False)",
            )

    def score(self, pool, ctx):
        self.prepare(ctx)
        table = ScoreTable(
            self.method,
            provenance={
                "rule": "ifd",
                "threshold": self.threshold,
                "prompt_template": self.prompt_template,
                "direct_span_policy": self.direct_span_policy,
                "scorer": self.scorer_identity,
                "pool_fingerprint": ctx.pool_fingerprint,
            },
        )
        self._ifd_rows = []
        self._truncated = 0
        conditioned_tokens = 0
        for sample_id in pool.ids:
            example = pool.example(sample_id)
            prompt_text, direct_text = self._prompt_text(example), self._direct_text(example)
            if not direct_text.strip():
                table.set(sample_id, None, valid=False, reason="empty_answer")
                self._ifd_rows.append({"sample_id": sample_id, "eligible": False, "ifd": None})
                continue
            try:
                limit_c, limit_d = self._windows(example)
                sc = self.scorer.nll(prompt_text, direct_text, conditioned=True, max_length=limit_c)
                sd = self.scorer.nll(direct_text, direct_text, conditioned=False, max_length=limit_d)
            except BaselineError:
                raise
            except Exception as exc:  # backend failure is a run failure, not a zero score
                raise BaselineError(
                    Codes.BLOCKED_RESOURCE,
                    "IFD scorer failed on a pool record",
                    sample_id=sample_id,
                    error=f"{type(exc).__name__}: {exc}",
                ) from exc
            result = ifd_from_losses(
                sc["sum_nll"],
                sc["tokens"],
                sd["sum_nll"],
                sd["tokens"],
                max_token_count_delta=self.max_token_count_delta,
            )
            conditioned_tokens += result.conditioned_tokens
            eligible = is_eligible(result, self.threshold)
            if sc.get("truncated") or sd.get("truncated"):
                self._truncated += 1
            if result.valid:
                table.set(
                    sample_id,
                    result.ifd,
                    valid=eligible,
                    reason=None if eligible else "above_ifd_threshold",
                    provenance={
                        "mean_nll_conditioned": result.mean_nll_conditioned,
                        "mean_nll_direct": result.mean_nll_direct,
                        "log_ifd": result.log_ifd,
                        "conditioned_tokens": result.conditioned_tokens,
                        "direct_tokens": result.direct_tokens,
                    },
                )
            else:
                table.set(sample_id, None, valid=False, reason=result.reason)
            self._ifd_rows.append(
                {
                    "sample_id": sample_id,
                    "eligible": eligible,
                    "ifd": result.ifd,
                    "status": result.status,
                    "reason": result.reason,
                }
            )
        # Keep the raw *IFD* values for ranking; invalid rows carry no score.
        ranking = []
        for row in self._ifd_rows:
            if row["eligible"]:
                ranking.append(row)
        self._ranking = ranking
        self._conditioned_tokens = conditioned_tokens
        return table

    def select(self, scores, pool, ctx):
        ranking = getattr(self, "_ranking", None)
        if ranking is None:
            self.score(pool, ctx)
            ranking = self._ranking
        ids, shortfall, eligible_count = rank_and_take(ranking, ctx.quota)
        if shortfall:
            raise BaselineError(
                Codes.INFEASIBLE_QUOTA,
                "Fewer eligible candidates than K after the IFD threshold; do not backfill",
                requested=ctx.quota,
                eligible=eligible_count,
                threshold=self.threshold,
                invalid=scores.invalid_counts(pool.ids),
            )
        deviations = ["superfiltering.absolute_k"]
        if self.prompt_template == "pool_user":
            deviations.append("superfiltering.pool_user_prompt")
        if self.direct_span_policy == "full_answer":
            deviations.append("superfiltering.direct_span_full_answer")
        if getattr(self, "_truncated", 0):
            deviations.append("superfiltering.proxy_window_truncation")
        return StaticSelection(
            scores,
            ids,
            counts=Counts(
                candidate_unique_ids=len(pool),
                selected_unique_ids=len(ids),
                scored_tokens=self._conditioned_tokens,
            ),
            deviations=tuple(deviations),
            artifacts={"truncated_scores": getattr(self, "_truncated", 0), "threshold": self.threshold},
        )
