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

    def _cache_identity(self, ctx):
        return {
            "schema": "superfiltering-score-cache-v1",
            "rule": "ifd",
            "threshold": self.threshold,
            "prompt_template": self.prompt_template,
            "direct_span_policy": self.direct_span_policy,
            "max_proxy_length": self.max_proxy_length,
            "max_token_count_delta": self.max_token_count_delta,
            "scorer": self.scorer_identity,
            "pool_fingerprint": ctx.pool_fingerprint,
            "model": ctx.model,
            "domain": ctx.domain,
        }

    def _load_cached_part(self, cache_dir, identity, sample_id):
        if cache_dir is None:
            return None
        from pathlib import Path
        from ..common import read_json, digest, sha256_file
        key = digest({"identity": identity, "sample_id": sample_id})
        folder = Path(cache_dir) / key[:2] / key
        p = folder / "part.json"
        if not p.is_file():
            return None
        try:
            body = read_json(p)
            if body.get("schema") != "superfiltering-score-part-v1":
                return None
            if body.get("identity_key") != digest(identity) or body.get("sample_id") != sample_id:
                return None
            if body.get("part_hash") != digest({k: v for k, v in body.items() if k != "part_hash"}):
                return None
            return body["result"]
        except Exception:
            return None

    def _write_cached_part(self, cache_dir, identity, sample_id, result):
        if cache_dir is None:
            return
        from pathlib import Path
        from ..common import write_json, digest
        key = digest({"identity": identity, "sample_id": sample_id})
        folder = Path(cache_dir) / key[:2] / key
        folder.mkdir(parents=True, exist_ok=True)
        body = {"schema": "superfiltering-score-part-v1", "identity_key": digest(identity),
                "sample_id": sample_id, "result": result}
        body["part_hash"] = digest(body)
        write_json(folder / "part.json", body)

    def score(self, pool, ctx):
        self.prepare(ctx)
        from pathlib import Path
        from ..common import write_json, digest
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
        cache_dir = getattr(self, "score_cache_dir", None)
        identity = self._cache_identity(ctx)
        reused = 0
        computed = 0

        def compute_one(example, sample_id):
            direct_text = self._direct_text(example)
            if not direct_text.strip():
                return {"ifd_row": {"sample_id": sample_id, "eligible": False, "ifd": None},
                        "table": {"value": None, "valid": False, "reason": "empty_answer"},
                        "conditioned_tokens": 0, "truncated_delta": 0}
            prompt_text = self._prompt_text(example)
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
            eligible = is_eligible(result, self.threshold)
            truncated_delta = 1 if (sc.get("truncated") or sd.get("truncated")) else 0
            if result.valid:
                table_state = {
                    "value": result.ifd, "valid": bool(eligible),
                    "reason": None if eligible else "above_ifd_threshold",
                    "provenance": {
                        "mean_nll_conditioned": result.mean_nll_conditioned,
                        "mean_nll_direct": result.mean_nll_direct,
                        "log_ifd": result.log_ifd,
                        "conditioned_tokens": result.conditioned_tokens,
                        "direct_tokens": result.direct_tokens,
                    },
                }
            else:
                table_state = {"value": None, "valid": False, "reason": result.reason}
            ifd_row = {"sample_id": sample_id, "eligible": bool(eligible), "ifd": result.ifd,
                       "status": result.status, "reason": result.reason}
            return {"ifd_row": ifd_row, "table": table_state,
                    "conditioned_tokens": result.conditioned_tokens,
                    "truncated_delta": truncated_delta}

        for sample_id in pool.ids:
            example = pool.example(sample_id)
            cached = self._load_cached_part(cache_dir, identity, sample_id)
            if cached is not None:
                part = cached
                reused += 1
            else:
                part = compute_one(example, sample_id)
                self._write_cached_part(cache_dir, identity, sample_id, part)
                computed += 1
            conditioned_tokens += int(part.get("conditioned_tokens") or 0)
            self._truncated += int(part.get("truncated_delta") or 0)
            table_state = part["table"]
            if table_state.get("valid"):
                table.set(sample_id, table_state.get("value"), valid=True,
                          reason=table_state.get("reason"),
                          provenance=table_state.get("provenance"))
            else:
                table.set(sample_id, table_state.get("value"), valid=False,
                          reason=table_state.get("reason"))
            self._ifd_rows.append(part["ifd_row"])
        # Keep the raw *IFD* values for ranking; invalid rows carry no score.
        ranking = [row for row in self._ifd_rows if row["eligible"]]
        self._ranking = ranking
        self._conditioned_tokens = conditioned_tokens
        self.last_cache_stats = {
            "schema": "superfiltering-score-cache-stats-v1",
            "identity_key": digest(identity),
            "reused_parts": reused, "computed_parts": computed,
            "total_parts": reused + computed,
            "cache_dir": str(Path(cache_dir).resolve()) if cache_dir else None,
        }
        stats_path = getattr(self, "score_cache_stats_path", None)
        if stats_path:
            write_json(Path(stats_path), self.last_cache_stats)
        table.provenance["conditioned_tokens"] = conditioned_tokens
        table.provenance["truncated_rows"] = self._truncated
        table.provenance["score_parts_reused"] = reused
        table.provenance["score_parts_computed"] = computed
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
