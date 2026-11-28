"""Tool surface exposed to an external agent, with server-side enforcement.

The tools are plain Python methods.  Whatever the agent runs inside its own
workspace, it can only change the training set through ``materialize_selection``
and can only spend evaluation budget through ``evaluate_selection``.  File-system
isolation is the launcher's job; this module makes the *protocol* impossible to
skip even when the agent has a shell.
"""

from __future__ import annotations

from ..autoselection.quota_adapter import apply_quota
from ..common import digest
from ..errors import BaselineError, Codes

TOOL_NAMES = (
    "describe_pool",
    "read_samples",
    "inspect_features",
    "materialize_selection",
    "evaluate_selection",
    "get_history",
    "finalize_selection",
)


class SelectionBroker:
    def __init__(
        self,
        *,
        pool,
        k,
        max_reads=256,
        max_evaluations=3,
        features=None,
        evaluator=None,
        ledger=None,
        already_exposed=(),
    ):
        self.pool = pool
        self.k = int(k)
        self.max_reads = int(max_reads)
        self.max_evaluations = int(max_evaluations)
        self.features = features or {}
        self.evaluator = evaluator
        self.ledger = ledger
        self.reads = 0
        self.evaluations = 0
        self.candidates = {}
        self.history = []
        self.finalized = None
        self.already_exposed = set(already_exposed)

    # -- tool implementations -------------------------------------------
    def describe_pool(self, domain=None, fields=None):
        allowed = fields or ["id", "skills", "answer_chars", "answer_tokens"]
        example = self.pool.example(self.pool.ids[0])
        schema = {
            "id": "string",
            "skills": "list[string]",
            "answer_chars": "int",
            "answer_tokens": "int|null",
        }
        unknown = [f for f in allowed if f not in schema]
        if unknown:
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown field requested", fields=unknown)
        return {
            "domain": domain or self.pool.domain,
            "rows": len(self.pool),
            "fields": {name: schema[name] for name in allowed},
            "k": self.k,
            "example_id_format": example.sample_id.split("-")[0] + "-<question_hash>",
            "already_exposed_ids": len(self.already_exposed),
        }

    def read_samples(self, ids=None, limit=16):
        if not isinstance(limit, int) or limit < 1 or limit > 256:
            raise BaselineError(Codes.INVALID_CONFIG, "limit must be in [1,256]")
        if ids is None:
            ids = list(self.pool.ids)[:limit]
        if len(ids) > limit:
            raise BaselineError(Codes.BUDGET_EXHAUSTED, "Read request exceeds the per-call limit", requested=len(ids), limit=limit)
        if self.reads + len(ids) > self.max_reads:
            raise BaselineError(Codes.BUDGET_EXHAUSTED, "Sample read budget exhausted", used=self.reads, budget=self.max_reads)
        out = []
        for sample_id in ids:
            example = self.pool.example(sample_id)
            out.append(
                {
                    "id": example.sample_id,
                    "skills": list(example.skills),
                    "answer_chars": example.answer_chars,
                    "answer_tokens": example.answer_tokens,
                    "prompt": example.prompt[:2000],
                    "answer": example.answer[:2000],
                }
            )
        self.reads += len(ids)
        self.history.append({"tool": "read_samples", "count": len(ids), "reads_used": self.reads})
        return {"samples": out, "reads_used": self.reads, "reads_left": self.max_reads - self.reads}

    def inspect_features(self, feature_id, limit=32):
        scores = self.features.get(feature_id)
        if scores is None:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Feature is not available", feature=feature_id)
        items = sorted(
            ((i, scores[i]) for i in self.pool.ids if scores.get(i) is not None),
            key=lambda pair: (-pair[1], pair[0]),
        )[: int(limit)]
        self.history.append({"tool": "inspect_features", "feature": feature_id})
        return {"feature": feature_id, "available": len([1 for i in self.pool.ids if scores.get(i) is not None]), "top": items}

    def materialize_selection(self, *, ids=None, recipe=None, ranking=None):
        if self.finalized is not None:
            raise BaselineError(Codes.INTEGRITY, "Selection was finalized; no further materialization")
        if ids is None:
            raise BaselineError(Codes.INVALID_RECIPE, "Provide the ordered list of pool IDs")
        quota = apply_quota(
            list(ids),
            self.k,
            self.pool.ids,
            ranking=ranking,
            seed=0,
            recipe_name=(recipe or {}).get("recipe_name") if isinstance(recipe, dict) else "agent",
        )
        selection_hash = quota["selection_hash"]
        self.candidates[selection_hash] = {"ids": list(quota["ids"]), "recipe": recipe, "quota": quota, "evaluated": False}
        self.history.append({"tool": "materialize_selection", "selection_hash": selection_hash, "ids": len(quota["ids"])})
        return {
            "selection_hash": selection_hash,
            "ids_count": len(quota["ids"]),
            "dropped": quota["dropped"],
            "duplicates_removed": quota["duplicates_removed"],
        }

    def evaluate_selection(self, selection_hash):
        candidate = self.candidates.get(selection_hash)
        if candidate is None:
            raise BaselineError(Codes.INVALID_RECIPE, "Unknown selection hash; materialize first")
        if self.evaluator is None:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "No evaluation broker configured")
        if candidate["evaluated"]:
            raise BaselineError(Codes.BUDGET_EXHAUSTED, "This candidate already consumed an evaluation")
        if self.evaluations >= self.max_evaluations:
            raise BaselineError(Codes.BUDGET_EXHAUSTED, "Full evaluation budget exhausted", budget=self.max_evaluations)
        self.evaluations += 1
        result = self.evaluator.evaluate(
            recipe_name=(candidate["recipe"] or {}).get("recipe_name", "agent"),
            ids=candidate["ids"],
            state={"output_rows": len(candidate["ids"])},
            selection_hash=selection_hash,
        )
        candidate["evaluated"] = True
        candidate["score"] = result.get("score")
        self.history.append({"tool": "evaluate_selection", "selection_hash": selection_hash, "score": result.get("score")})
        return {
            "selection_hash": selection_hash,
            "score": result.get("score"),
            "task_scores": result.get("task_scores"),
            "evaluations_used": self.evaluations,
            "evaluations_left": self.max_evaluations - self.evaluations,
            "synthetic": result.get("synthetic", False),
        }

    def get_history(self, cursor=0):
        cursor = max(0, int(cursor))
        return {"cursor": len(self.history), "items": self.history[cursor:]}

    def finalize_selection(self, selection_hash):
        candidate = self.candidates.get(selection_hash)
        if candidate is None:
            raise BaselineError(Codes.INVALID_RECIPE, "Unknown selection hash")
        if self.finalized is not None:
            raise BaselineError(Codes.INTEGRITY, "A selection was already finalized")
        self.finalized = {
            "selection_hash": selection_hash,
            "ids": candidate["ids"],
            "recipe": candidate["recipe"],
            "score": candidate.get("score"),
            "final_hash": digest({"ids": candidate["ids"], "selection_hash": selection_hash}),
        }
        self.history.append({"tool": "finalize_selection", "selection_hash": selection_hash})
        return {"status": "finalized", "final_hash": self.finalized["final_hash"], "ids": len(candidate["ids"])}


class ToolBridge:
    """JSON-facing wrapper around a broker, for an MCP/CLI tool server."""

    def __init__(self, broker: SelectionBroker):
        self.broker = broker

    def specs(self):
        return {
            "describe_pool": {"args": ["domain", "fields"], "returns": "schema/size"},
            "read_samples": {"args": ["ids", "limit"], "returns": "original samples; counted"},
            "inspect_features": {"args": ["feature_id", "limit"], "returns": "allowed statistics"},
            "materialize_selection": {"args": ["ids", "recipe", "ranking"], "returns": "selection_hash, K check"},
            "evaluate_selection": {"args": ["selection_hash"], "returns": "dev metric + budget"},
            "get_history": {"args": ["cursor"], "returns": "feedback history"},
            "finalize_selection": {"args": ["selection_hash"], "returns": "immutable final hash"},
        }

    def call(self, name, arguments=None):
        if name not in TOOL_NAMES:
            raise BaselineError(Codes.INVALID_CONFIG, "Unknown tool", name=name)
        arguments = arguments or {}
        return getattr(self.broker, name)(**arguments)
