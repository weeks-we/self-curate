"""Model/template-bound agent guidance, diagnostic delivery and skill receipts.

Keeps program facts (candidate supply, measured ability, prior interventions)
separate from model recommendations.  Rounds 2/3 prefer no more than half of
the skill catalog, without forcing expansion when supply/evidence is small;
the recommendation and the final selected skills are written into a receipt.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import write


class AgentLinkageError(ValueError):
    pass


def round_skill_advisor(skills, *, current_scores=None, supply=None, prior_interventions=None,
                        round_index=1, evidence_refs=()):
    """Deterministic bounded suggestion; no fabricated coverage/goal expansion."""
    skills = list(skills)
    if not skills or len(set(skills)) != len(skills):
        raise AgentLinkageError("Skill catalog must be nonempty and unique")
    current_scores = current_scores or {}
    supply = supply or {}
    prior_interventions = prior_interventions or []
    if type(round_index) is not int or round_index < 1:
        raise AgentLinkageError("round_index must be positive int")
    half_limit = max(1, len(skills) // 2)
    limit = len(skills) if round_index == 1 else half_limit
    prior = Counter()
    prior_failed = Counter()
    for item in prior_interventions:
        if not isinstance(item, dict):
            continue
        for s in item.get("main_skills") or ():
            if s in skills:
                prior[s] += 1
                if item.get("outcome") in ("reject", "failed", "no_improvement", "blocked"):
                    prior_failed[s] += 1
    ranked = []
    for skill in skills:
        available = int(supply.get(skill, 1) or 0)
        score = current_scores.get(skill)
        if isinstance(score, dict):
            score = score.get("mean", score.get("value", score.get("score")))
        numeric = isinstance(score, (int, float)) and not isinstance(score, bool)
        # lower score -> larger improvement need; equal scoring not treated as hard gate
        need = (1.0 - float(score)) if numeric else 0.5
        if score is not None and numeric:
            need = max(0.0, need)
        intervention_penalty = 0.1 * prior_failed.get(skill, 0)
        has_supply = available > 0
        if not has_supply:
            continue  # never force expansion when no candidates
        ranked.append({
            "skill": skill, "available": available,
            "current_ability": score if numeric else None,
            "improvement_space": need if numeric else "unknown",
            "prior_interventions": prior.get(skill, 0),
            "prior_failed": prior_failed.get(skill, 0),
            "rank_score": (need - intervention_penalty, -prior_failed.get(skill, 0),
                           available, skill),
        })
    ranked.sort(key=lambda row: (-row["rank_score"][0], row["rank_score"][1],
                                 -row["rank_score"][2], row["rank_score"][3]))
    selected = [row["skill"] for row in ranked[:limit]]
    return {
        "schema": "exp002-round-skill-guidance-v1",
        "round_index": round_index, "skill_catalog": skills,
        "half_skill_limit": half_limit,
        "preferred_max_skills": limit,
        "suggested_skills": selected,
        "ranked_evidence": ranked,
        "evidence_basis": ["current_ability", "improvement_space", "candidate_supply",
                           "prior_intervention_results"],
        "forced_expansion": False,
        "insufficient_supply_skills": [s for s in skills
                                       if int(supply.get(s, 1) or 0) <= 0],
        "model_recommendation_only": True,
        "facts_vs_model_suggestion": "facts are code-owned; final Lopt choice validated separately",
        "evidence_refs": list(evidence_refs),
    }


def build_round_skill_receipt(*, skills, round_index, final_main_skills,
                              current_scores=None, supply=None,
                              prior_interventions=None, evidence_refs=()):
    final = list(final_main_skills)
    if not final or len(set(final)) != len(final) or set(final) - set(skills):
        raise AgentLinkageError("Final round main_skills invalid or outside catalog")
    guidance = round_skill_advisor(
        skills, current_scores=current_scores, supply=supply,
        prior_interventions=prior_interventions, round_index=round_index,
        evidence_refs=evidence_refs)
    half_limit = guidance["half_skill_limit"]
    receipt = {
        "schema": "exp002-round-skill-receipt-v1",
        "round_index": round_index,
        "skill_catalog": list(skills),
        "final_main_skills": final,
        "guidance": guidance,
        "additional_skills_override": [s for s in final
                                       if s not in guidance["suggested_skills"]],
        "half_skill_limit_applies": round_index >= 2,
        "within_half_limit": (len(final) <= half_limit if round_index >= 2 else True),
        "forced_expansion": False,
        "evidence_refs": list(evidence_refs),
        "written_by": "coordinator",
    }
    receipt["receipt_hash"] = digest(receipt)
    return receipt


def history_and_failure_zones(entries, *, outer_round, trace_enabled=True, max_items=64):
    """Lightweight prior-round diagnostics and forbidden/failed zones for prompts.

    Only summaries and evidence refs are included; sample IDs/orders/paths are
    stripped by the caller's sanitizer or here.  Current-round entries remain in
    the structured round history field; this returns earlier rounds' summaries.
    """
    from self_curate.contracts import digest as _d
    diagnostics, zones = [], []
    forbidden_keys = {"training_order", "data_id", "data_ids", "sample_id", "sample_ids",
                      "path", "nodes", "selected", "order", "flow_path", "lexec_path",
                      "leval_path", "source", "node_id", "events", "sample_turnover",
                      "selected_delta"}
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()
                    if k not in forbidden_keys and "data_id" not in str(k)
                    and "sample_id" not in str(k)}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        rnd = int(entry.get("round", 0) or 0)
        if rnd >= int(outer_round):
            continue
        item = {
            "round": rnd, "attempt": entry.get("attempt"), "role": entry.get("role"),
            "action": entry.get("action"),
            "result": clean(entry.get("result") or {}),
            "impact": clean(entry.get("impact")),
            "limitations": clean(entry.get("limitations")),
            "next_attention": clean(entry.get("next_attention")),
            "evidence_refs": ([_d(str(r))[:16] for r in entry.get("evidence_refs") or ()]
                              if not trace_enabled else list(entry.get("evidence_refs") or ())),
        }
        diagnostics.append(item)
        text = " ".join(str(x).lower() for x in (
            entry.get("action"), entry.get("result"), entry.get("limitations"),
            entry.get("next_attention")))
        if any(token in text for token in ("stop", "exhaust", "reject", "infeasible",
                                           "violation", "noop", "turnover", "failed",
                                           "forbidden", "cannot", "blocked")):
            zones.append(clean({
                "round": rnd, "attempt": entry.get("attempt"), "action": entry.get("action"),
                "result": entry.get("result"), "limitations": entry.get("limitations"),
                "next_attention": entry.get("next_attention"),
                "evidence_refs": item["evidence_refs"],
            }))
    return {"prior_round_diagnostics": diagnostics[-max_items:],
            "failure_zones": zones[-max_items:],
            "excluded_current_round_duplicate": True,
            "returned_count": {"diagnostics": len(diagnostics[-max_items:]),
                               "failure_zones": len(zones[-max_items:])}}
