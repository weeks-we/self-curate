"""Cold vs warm cost views over the append-only ledger.

The protocol demands two numbers, not one:

* ``cold_end_to_end`` — what this method costs if its caches, warmup, SAE and
  failed attempts all have to be produced for it alone;
* ``warm_reuse`` — the incremental cost when an explicitly shareable cache is
  already valid.

Final-test cost is reported separately so a table can show both with and without
it.  Everything is derived from recorded rows; nothing is estimated.
"""

from __future__ import annotations

from .errors import BaselineError, Codes

TOKEN_FIELDS = ("input_tokens", "response_tokens", "scored_tokens", "api_input_tokens", "api_output_tokens")
COUNT_FIELDS = (
    "candidate_unique_ids",
    "selected_unique_ids",
    "trained_unique_ids",
    "trained_example_presentations",
    "optimizer_steps",
)
COST_FIELDS = ("gpu_hours", "api_usd", "wall_seconds")


def _sum(rows):
    totals = {name: 0 for name in (*TOKEN_FIELDS, *COUNT_FIELDS)}
    totals.update({name: 0.0 for name in COST_FIELDS})
    for row in rows:
        for name in (*TOKEN_FIELDS, *COUNT_FIELDS):
            totals[name] += int(row.get(name, 0) or 0)
        for name in COST_FIELDS:
            totals[name] += float(row.get(name, 0.0) or 0.0)
    totals["rows"] = len(rows)
    totals["gpu_hours"] = round(totals["gpu_hours"], 6)
    totals["api_usd"] = round(totals["api_usd"], 6)
    totals["wall_seconds"] = round(totals["wall_seconds"], 6)
    return totals


def cost_report(rows, *, shared_stages=(), final_test_stage="final_test", amortization=1, stage_prefixes=None):
    """Return cold/warm totals plus a per-stage breakdown.

    ``shared_stages`` are stages whose result can be reused by another method
    (for example a warmup trajectory shared by LESS and NICE).  They stay in the
    cold total and are divided by ``amortization`` in the warm total.  They never
    become free.
    """
    if isinstance(amortization, bool) or not isinstance(amortization, int) or amortization < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "amortization must be a positive integer")
    rows = [dict(row) for row in rows]
    for row in rows:
        if not row.get("stage"):
            raise BaselineError(Codes.INTEGRITY, "Ledger row without a stage")
    shared = set(shared_stages)
    final_rows = [row for row in rows if row.get("stage") == final_test_stage]
    cold_rows = [row for row in rows if row.get("stage") != final_test_stage]
    warm_rows = []
    for row in cold_rows:
        entry = dict(row)
        if entry["stage"] in shared:
            for name in (*TOKEN_FIELDS, *COUNT_FIELDS):
                if name in entry:
                    entry[name] = int(entry[name]) / amortization
            for name in COST_FIELDS:
                if name in entry:
                    entry[name] = float(entry[name]) / amortization
        warm_rows.append(entry)
    by_stage = {}
    for row in rows:
        stage = row["stage"]
        by_stage.setdefault(stage, []).append(row)
    return {
        "schema": "baseline-cost-report-v1",
        "cold_end_to_end": _sum(cold_rows),
        "warm_reuse": _sum(warm_rows),
        "final_test": _sum(final_rows),
        "with_final_test": _sum(rows),
        "shared_stages": sorted(shared),
        "amortization": amortization,
        "stages": {stage: _sum(stage_rows) for stage, stage_rows in sorted(by_stage.items())},
        "failed_rows": sum(1 for row in rows if row.get("status") == "failed"),
        "note": "shared stages stay charged in cold and are amortized only in warm",
    }
