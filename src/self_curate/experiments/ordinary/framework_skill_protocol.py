"""Versioned skill-conditioned framework protocol helpers.

This module is deterministic policy/aggregation code, not a second runner.
It owns the pieces the handoff fixes explicitly:

* the 10% initial-pool quota ``[q, q, K-2q]`` frozen before any round;
* per-skill development sets of 20 tasks, shared by ability evaluation and
  NICE targets but never called a final generalisation set;
* ``skill_conditioned_v1`` scoring (implemented in ``framework_nice``);
* per-round structured history that only contains the current outer round;
* context composition reports with explicit over-limit rejection.

Nothing here selects data by free-form semantics or invents missing coverage.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from self_curate.contracts import digest
from self_curate.contracts.types import require

PROTOCOL = "skill_conditioned_v1"
HISTORY_PROTOCOL = "structured_round_v1"
ROUNDS = 3
MAX_INNER_ATTEMPTS = 5
DEV_PER_SKILL = 20
POOL_FRACTION = 0.10
CONTEXT_LIMITS = (8192, 16384, 32768)


def quota_plan(pool_size, *, fraction=POOL_FRACTION):
    """Freeze K=floor(10%N) and [q,q,K-2q] for three rounds."""
    require(type(pool_size) is int and pool_size > 0, "pool size must be positive")
    require(0 < fraction < 1, "fraction must be inside (0,1)")
    K = math.floor(fraction * pool_size)
    require(K >= 3, "10% pool is too small for three nonempty rounds")
    q = K // 3
    quotas = [q, q, K - 2 * q]
    require(sum(quotas) == K, "quota sum changed")
    return {"protocol": PROTOCOL, "fraction": fraction, "N": pool_size,
            "K": K, "q": q, "quotas": quotas,
            "rounding": "floor_then_head_remainder",
            "identity": digest({"protocol": PROTOCOL, "N": pool_size,
                                "fraction": fraction, "K": K, "quotas": quotas})}


def skill_conditioned_scores(*, sample_scores, skill_by_sample, main_skills):
    """Per-skill mean of sample max, then equal-weight macro mean.

    Kept as an independent reference implementation of the production
    aggregation; it rejects samples outside the frozen skill set and reports
    missing coverage instead of filling zero.
    """
    skills = tuple(main_skills)
    require(skills and len(set(skills)) == len(skills), "main_skills must be unique")
    per_skill = defaultdict(list)
    memberships = Counter()
    outside = []
    for sample_id, row in sample_scores.items():
        labels = set(skill_by_sample.get(sample_id, ()))
        overlap = labels & set(skills)
        if not overlap:
            outside.append(sample_id)
            continue
        maximum = row.get("max") if isinstance(row, dict) else None
        require(maximum is not None and math.isfinite(float(maximum)),
                "sample score is missing/nonfinite")
        for skill in overlap:
            per_skill[skill].append(float(maximum))
            memberships[sample_id] += 1
    if outside:
        raise ValueError("Batch contains samples outside the frozen skill set: "
                         + str(sorted(outside)))
    missing = [skill for skill in skills if not per_skill.get(skill)]
    if missing:
        return {"comparable": False, "reason": "MISSING_SKILL_COVERAGE",
                "missing_skills": missing, "skill_scores": {},
                "batch_value": None, "memberships": dict(sorted(memberships.items()))}
    scores = {skill: math.fsum(per_skill[skill]) / len(per_skill[skill])
              for skill in skills}
    macro = math.fsum(scores.values()) / len(skills)
    return {"comparable": True, "skill_scores": scores, "batch_value": macro,
            "memberships": dict(sorted(memberships.items())),
            "unique_samples": len(sample_scores),
            "skill_denominators": {s: len(per_skill[s]) for s in skills},
            "aggregation": "per_skill_mean_then_equal_macro_v1"}


def validate_label_rows(rows, *, required_skills=None):
    """Validate ID/content/source identity before production use.

    Labels are joined by ID and content/source identity, never by row position.
    Duplicate IDs, the same ID with different content, and duplicate question
    hashes with different sources are reported explicitly.
    """
    ids = [row.get("id") for row in rows]
    require(all(isinstance(i, str) and i for i in ids), "label rows need string IDs")
    duplicate_ids = [i for i, count in Counter(ids).items() if count > 1]
    if duplicate_ids:
        raise ValueError("Duplicate label IDs: " + str(duplicate_ids[:10]))
    by_id = {}
    by_question = defaultdict(list)
    for row in rows:
        content = row.get("content_hash") or digest(row.get("messages") or row)
        previous = by_id.get(row["id"])
        if previous is not None and previous != content:
            raise ValueError("Same label ID with different content: " + row["id"])
        by_id[row["id"]] = content
        question = row.get("question_hash")
        if question:
            by_question[question].append(row)
    collisions = {}
    for question, members in by_question.items():
        sources = {str((member.get("source") or {}).get("repo")
                       or (member.get("source") or {}).get("family")
                       or member.get("source_family") or "unknown")
                   for member in members}
        contents = {member.get("content_hash") or digest(member.get("messages") or member)
                    for member in members}
        if len(members) > 1:
            collisions[question] = {
                "answers": len(members),
                "content_variants": len(contents),
                "sources": sorted(sources),
                "requires_stable_record_ids": len(contents) > 1 or len(sources) > 0,
            }
    coverage = Counter()
    status = Counter()
    for row in rows:
        coverage.update(row.get("skills") or ())
        status[str(row.get("label_status") or "unknown")] += 1
    missing = [skill for skill in (required_skills or ()) if coverage[skill] == 0]
    return {"rows": len(rows), "unique_ids": len(set(ids)),
            "unique_question_hashes": len(by_question),
            "same_question_multi_answer": len(collisions),
            "question_collisions": dict(sorted(collisions.items())),
            "coverage": dict(sorted(coverage.items())),
            "label_status": dict(sorted(status.items())),
            "missing_skills": missing,
            "style_status": ("coverage_pending" if coverage.get("style", 0) == 0
                             else "covered"),
            "join_key": "id+content_hash+source_family"}


def freeze_training_pool(rows, *, max_length=None, length_by_id=None,
                         excluded_ids=(), benchmark_ids=()):
    """Build the frozen, deduplicated, length-admitted training pool.

    The caller supplies real record identities and per-model token lengths.
    ``LengthSelect`` only admits or excludes whole records; it never truncates.
    """
    excluded = set(excluded_ids) | set(benchmark_ids)
    seen_content = {}
    admitted = []
    drops = defaultdict(list)
    for row in rows:
        data_id = row.get("record_id") or row.get("id")
        require(isinstance(data_id, str) and data_id, "pool row needs record_id")
        require(data_id not in seen_content or seen_content[data_id] == row.get(
            "content_hash"), "Same pool ID with different content: " + data_id)
        if data_id in excluded:
            drops["excluded_or_benchmark"].append(data_id)
            continue
        content = row.get("content_hash") or digest(row.get("messages") or row)
        if content in seen_content:
            drops["duplicate_content"].append(data_id)
            continue
        seen_content[content] = data_id
        if max_length is not None:
            lengths = (length_by_id or {})
            if data_id not in lengths:
                raise ValueError("Length admission needs a real token length for "
                                 + data_id)
            if int(lengths[data_id]) > int(max_length):
                drops["over_length"].append(data_id)
                continue
        admitted.append(data_id)
    quota = quota_plan(len(admitted))
    return {"protocol": PROTOCOL, "N": len(admitted), "K": quota["K"],
            "quotas": quota["quotas"], "quota_identity": quota["identity"],
            "admitted_ids": admitted, "excluded": {k: list(v) for k, v in drops.items()},
            "max_length": max_length,
            "dedup": "exact_normalized_complete_content_hash_v1",
            "identity": digest({"admitted": admitted, "quota": quota["identity"],
                                "max_length": max_length})}


def select_skill_dev(rows, *, skills, per_skill=DEV_PER_SKILL,
                     train_excluded_ids=(), benchmark_ids=(), seed=42):
    """Held-out per-skill development tasks, frozen as an explicit ID list.

    Multi-label tasks may serve several skills; the report states both the
    per-skill count and the unique task total.  Style with no data is not
    fabricated.
    """
    require(per_skill > 0, "per-skill development size must be positive")
    blocked = set(train_excluded_ids) | set(benchmark_ids)
    by_skill = defaultdict(list)
    for row in rows:
        data_id = row.get("id")
        require(isinstance(data_id, str) and data_id, "dev row needs an ID")
        if data_id in blocked:
            continue
        labels = [skill for skill in (row.get("skills") or ()) if skill in set(skills)]
        for skill in labels:
            by_skill[skill].append(row)
    chosen = {}
    gaps = {}
    for skill in skills:
        candidates = sorted(by_skill.get(skill, ()),
                            key=lambda row: digest({"seed": seed, "skill": skill,
                                                    "id": row["id"],
                                                    "content": row.get("content_hash")
                                                    or digest(row.get("messages") or row)}))
        if len(candidates) < per_skill:
            gaps[skill] = {"available": len(candidates), "required": per_skill}
            continue
        chosen[skill] = [row["id"] for row in candidates[:per_skill]]
    unique = sorted({data_id for ids in chosen.values() for data_id in ids})
    return {"protocol": PROTOCOL, "per_skill": per_skill, "skills": list(skills),
            "skill_ids": chosen, "gaps": gaps, "unique_tasks": len(unique),
            "unique_ids": unique,
            "shared_multi_label": len(unique) < sum(len(v) for v in chosen.values()),
            "identity": digest({"chosen": chosen, "per_skill": per_skill,
                                "skills": list(skills), "seed": seed})}


def structured_history(entries, *, outer_round, max_entries=None):
    """Only the current outer round enters role prompts; originals stay durable."""
    selected = [dict(entry) for entry in entries
                if int(entry.get("round", -1)) == int(outer_round)]
    selected.sort(key=lambda e: (int(e.get("attempt", 0)),
                                 str(e.get("role", "")), str(e.get("action", ""))))
    if max_entries is not None and len(selected) > max_entries:
        raise ValueError("Structured round history exceeds explicit bound; "
                         "refuse rather than silently truncate")
    required = ("round", "attempt", "role", "situation", "action", "result",
                "impact", "limitations", "next_attention", "evidence_refs")
    for entry in selected:
        missing = [key for key in required if key not in entry]
        if missing:
            raise ValueError("Structured history entry misses: " + str(missing))
    return selected


def append_history_entry(entries, *, round, attempt, role, situation, action,
                         result, impact, limitations, next_attention,
                         evidence_refs):
    """Append one structured entry; numbers stay code-owned in ``result``."""
    require(role in ("lopt", "lexec", "leval", "system"), "Unknown history role")
    entry = {"round": int(round), "attempt": int(attempt), "role": role,
             "situation": situation, "action": action, "result": result,
             "impact": impact, "limitations": limitations,
             "next_attention": next_attention,
             "evidence_refs": list(evidence_refs)}
    entries.append(entry)
    return entry


def history_identity(entries, *, outer_round):
    selected = structured_history(entries, outer_round=outer_round)
    return digest({"protocol": HISTORY_PROTOCOL, "round": outer_round,
                   "entries": selected})


def context_report(*, role, prompt_tokens, tool_tokens, work_tokens, history_tokens,
                   output_reserve, limit):
    total = sum((prompt_tokens, tool_tokens, work_tokens, history_tokens,
                 output_reserve))
    return {"role": role, "limit": limit, "input_tokens": total,
            "prompt_tokens": prompt_tokens, "tool_tokens": tool_tokens,
            "work_tokens": work_tokens, "history_tokens": history_tokens,
            "output_reserve": output_reserve, "fits": total <= limit,
            "pressure_band": ("over" if total > limit else
                              "near" if total >= 0.9 * limit else "normal")}


def context_pressure(*, role, components, output_reserve, limits=CONTEXT_LIMITS):
    """Explicit 8k/16k/32k pressure bands; never silently truncate."""
    reports = {}
    for limit in limits:
        report = context_report(role=role, output_reserve=output_reserve,
                                limit=limit, **components)
        reports[str(limit)] = report
        if report["input_tokens"] > limit:
            report["decision"] = "reject_pre_request"
        elif report["pressure_band"] == "near":
            report["decision"] = "admit_with_margin"
        else:
            report["decision"] = "admit"
    return {"schema": "framework-context-pressure-v1", "role": role,
            "components": dict(components), "output_reserve": output_reserve,
            "limits": reports,
            "estimator": "char_token_counter_estimate",
            "real_tokenizer": False}
