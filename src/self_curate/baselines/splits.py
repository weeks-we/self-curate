"""Isolated pool splits for baseline methods.

A baseline may not draw its development set from the same pool it trains on and
then call it "development".  This module freezes three disjoint roles:

* ``selection_dev``: grouped by skill, one row per problem and (where possible)
  per source family; used only for gradients/feedback.
* ``warmup``: a small, source-diverse subset for LESS/NICE warmup.
* ``candidate``: everything that remains; the only pool a static selector may
  read.

Isolation is enforced by ID, question hash and source family.  Family isolation is
reported when the pool has too few families to satisfy the request; it is not
silently dropped.
"""

from __future__ import annotations

import math
from pathlib import Path

from .common import digest, seeded_order, sha256_file, write_json, write_jsonl
from .data import PoolView, development_split
from .errors import BaselineError, Codes

SCHEMA = "baseline-split-v1"


def family_of(source, metadata, question_hash):
    source = source or {}
    metadata = metadata or {}
    for value in (
        source.get("url"),
        metadata.get("url"),
    ):
        if value:
            return str(value)
    if metadata.get("source"):
        question_type = metadata.get("question_type")
        return f"{metadata['source']}|{question_type}" if question_type else str(metadata["source"])
    for value in (
        source.get("source_id"),
        metadata.get("source"),
    ):
        if value:
            return str(value)
    return f"__problem__:{question_hash}"


def _family(example):
    return family_of(example.source, example.metadata, example.question_hash)


def isolated_split(
    pool: PoolView,
    *,
    dev_per_skill=50,
    warmup_fraction=0.05,
    seed=42,
    group_key="skills",
    family_disjoint=True,
    allow_family_relaxation=False,
):
    if isinstance(dev_per_skill, bool) or not isinstance(dev_per_skill, int) or dev_per_skill < 0:
        raise BaselineError(Codes.INVALID_CONFIG, "dev_per_skill must be a nonnegative int")
    if not 0 <= float(warmup_fraction) < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "warmup_fraction must lie in [0,1)")
    examples = {example.sample_id: example for example in pool.examples()}
    by_skill = {}
    for example in pool.examples():
        for skill in example.skills or ():
            by_skill.setdefault(skill, []).append(example.sample_id)
    if not by_skill:
        raise BaselineError(Codes.INSUFFICIENT_POOL, "No labeled skills for a grouped dev split")

    dev_ids, dev_hashes, dev_families = [], set(), set()
    groups = {}
    shortages = {}
    family_reuse = 0
    for skill in sorted(by_skill):
        ordered = seeded_order(by_skill[skill], f"{seed}:dev:{skill}")
        chosen = []
        deferred = []
        for sample_id in ordered:
            example = examples[sample_id]
            if example.question_hash in dev_hashes:
                continue
            family = _family(example)
            if family_disjoint and family in dev_families:
                deferred.append(sample_id)
                continue
            chosen.append(sample_id)
            dev_hashes.add(example.question_hash)
            dev_families.add(family)
            if len(chosen) == dev_per_skill:
                break
        if len(chosen) < dev_per_skill:
            # Allow a family to appear twice only after exhausting distinct ones;
            # count it so the report shows the relaxation.
            for sample_id in deferred:
                example = examples[sample_id]
                if example.question_hash in dev_hashes:
                    continue
                chosen.append(sample_id)
                dev_hashes.add(example.question_hash)
                dev_families.add(_family(example))
                family_reuse += 1
                if len(chosen) == dev_per_skill:
                    break
        groups[skill] = chosen
        dev_ids.extend(chosen)
        if len(chosen) < dev_per_skill:
            shortages[skill] = len(chosen)
    if len(set(dev_ids)) != len(dev_ids):
        raise BaselineError(
            Codes.INFEASIBLE_QUOTA,
            "A development row was assigned to two skill groups; refusing to duplicate it",
        )

    remaining = [
        sample_id
        for sample_id in pool.ids
        if sample_id not in set(dev_ids)
        and examples[sample_id].question_hash not in dev_hashes
        and (not family_disjoint or _family(examples[sample_id]) not in dev_families)
    ]
    if not remaining:
        raise BaselineError(
            Codes.INSUFFICIENT_POOL,
            "No rows remain after excluding development questions and families",
            dev_rows=len(dev_ids),
        )
    if warmup_fraction == 0:
        warmup_ids = []
    else:
        target = max(1, int(round(len(pool) * float(warmup_fraction))))
        target = min(target, len(remaining))
        ordered = seeded_order(remaining, f"{seed}:warmup")
        chosen, chosen_families = [], set()
        if family_disjoint:
            for sample_id in ordered:
                family = _family(examples[sample_id])
                if family in chosen_families:
                    continue
                chosen.append(sample_id)
                chosen_families.add(family)
                if len(chosen) == target:
                    break
            if len(chosen) < target:
                if not allow_family_relaxation:
                    raise BaselineError(
                        Codes.INSUFFICIENT_POOL,
                        "Not enough distinct source families for a family-disjoint warmup; "
                        "lower the fraction or pass allow_family_relaxation and record the overlap",
                        target=target,
                        available=len(chosen),
                    )
                for sample_id in ordered:
                    if len(chosen) == target:
                        break
                    if sample_id not in chosen:
                        chosen.append(sample_id)
        else:
            chosen = ordered[:target]
        warmup_ids = chosen
    warmup_set = set(warmup_ids)
    warmup_hashes = {examples[sample_id].question_hash for sample_id in warmup_ids}
    warmup_families = {_family(examples[sample_id]) for sample_id in warmup_ids}
    candidate_ids = [
        sample_id
        for sample_id in remaining
        if sample_id not in warmup_set
        and examples[sample_id].question_hash not in warmup_hashes
        and (
            not family_disjoint
            or allow_family_relaxation
            or _family(examples[sample_id]) not in warmup_families
        )
    ]
    relaxed_family_overlap = 0
    if family_disjoint and allow_family_relaxation:
        relaxed_family_overlap = sum(
            1
            for sample_id in candidate_ids
            if _family(examples[sample_id]) in warmup_families
        )
    if not candidate_ids:
        raise BaselineError(
            Codes.INSUFFICIENT_POOL,
            "Split leaves no candidate rows after question/family isolation",
            dev=len(dev_ids),
            warmup=len(warmup_ids),
        )
    if set(dev_ids) & set(candidate_ids) or set(dev_ids) & warmup_set or warmup_set & set(candidate_ids):
        raise BaselineError(Codes.INTEGRITY, "Split roles are not disjoint")
    if family_disjoint:
        candidate_families = {_family(examples[sample_id]) for sample_id in candidate_ids}
        if candidate_families & dev_families:
            raise BaselineError(Codes.INTEGRITY, "Candidate shares a source family with development")
        if not allow_family_relaxation and (candidate_families & warmup_families or warmup_families & dev_families):
            raise BaselineError(Codes.INTEGRITY, "Source families overlap across warmup/candidate roles")

    return {
        "schema": SCHEMA,
        "pool_fingerprint": pool.fingerprint(),
        "seed": seed,
        "dev": {
            "groups": groups,
            "ids": sorted(set(dev_ids)),
            "questions": sorted(dev_hashes),
            "families": sorted(dev_families),
            "shortages": shortages,
            "family_reuse": family_reuse,
        },
        "warmup": {
            "ids": list(warmup_ids),
            "fraction": float(warmup_fraction),
            "questions": sorted(warmup_hashes),
            "families": sorted(warmup_families),
        },
        "candidate": {
            "ids": list(candidate_ids),
            "questions": sorted({examples[sample_id].question_hash for sample_id in candidate_ids}),
            "families": sorted({_family(examples[sample_id]) for sample_id in candidate_ids}),
        },
        "family_disjoint": bool(family_disjoint),
        "allow_family_relaxation": bool(allow_family_relaxation),
        "relaxed_family_overlap": int(relaxed_family_overlap),
    }


def assert_dev_isolated(pool, dev_rows):
    """Refuse a dev file that shares an ID, question hash or source family with candidates."""
    candidate_ids = set(pool.ids)
    candidate_questions = {pool.example(sample_id).question_hash for sample_id in pool.ids}
    candidate_families = {family_of(pool.example(i).source, pool.example(i).metadata, pool.example(i).question_hash) for i in pool.ids}
    dev_questions = set()
    dev_families = set()
    for row in dev_rows:
        sample_id = row.get("sample_id")
        if sample_id in candidate_ids:
            raise BaselineError(
                Codes.INTEGRITY,
                "Development rows overlap the candidate pool; refuse to call this an isolated split",
                sample_id=sample_id,
            )
        question_hash = row.get("question_hash") or digest(row.get("messages") or row)
        family = family_of(row.get("source"), row.get("metadata"), question_hash)
        dev_questions.add(question_hash)
        dev_families.add(family)
    sibling = dev_questions & candidate_questions
    if sibling:
        raise BaselineError(
            Codes.INTEGRITY,
            "A development question has a sibling in the candidate pool",
            question_hash=sorted(sibling)[0],
        )
    shared_family = dev_families & candidate_families
    if shared_family:
        raise BaselineError(
            Codes.INTEGRITY,
            "A development source family appears in the candidate pool",
            family=sorted(shared_family)[0],
        )
    return {"dev_rows": len(dev_rows), "questions": len(dev_questions), "families": len(dev_families)}


def isolate_dev_rows(pool, dev_rows):
    return assert_dev_isolated(pool, dev_rows)


def write_split(pool_dir, output, *, dev_per_skill=50, warmup_fraction=0.05, seed=42, allow_family_relaxation=False):
    """Materialize warmup/candidate pool dirs plus a dev record file.

    The dev file carries full records (not just IDs) so its collector never has
    to read the candidate pool; the candidate pool excludes every dev ID.
    """
    from .integration import make_subpool

    pool = PoolView.load(pool_dir)
    split = isolated_split(pool, dev_per_skill=dev_per_skill, warmup_fraction=warmup_fraction, seed=seed, allow_family_relaxation=allow_family_relaxation)
    output = Path(output)
    if (output / "split.json").exists():
        raise BaselineError(Codes.INTEGRITY, "Split output already exists", path=str(output))
    output.mkdir(parents=True, exist_ok=True)
    dev_file = output / "selection_dev.jsonl"
    index = {}
    for line in (pool.root / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            import json

            row = json.loads(line)
            index[row["id"]] = row
    skill_of = {}
    for skill, ids in split["dev"]["groups"].items():
        for sample_id in ids:
            skill_of.setdefault(sample_id, []).append(skill)
    write_jsonl(
        dev_file,
        [
            {**index[sample_id], "sample_id": sample_id, "groups": sorted(skill_of[sample_id])}
            for sample_id in split["dev"]["ids"]
        ],
    )
    warmup_file = output / "warmup-ids.jsonl"
    write_jsonl(warmup_file, [{"sample_id": sample_id} for sample_id in split["warmup"]["ids"]])
    candidate_file = output / "candidate-ids.jsonl"
    write_jsonl(candidate_file, [{"sample_id": sample_id} for sample_id in split["candidate"]["ids"]])
    warmup_pool = make_subpool(pool_dir, warmup_file, output / "warmup-pool")
    candidate_pool = make_subpool(pool_dir, candidate_file, output / "candidate-pool")
    manifest = {
        **split,
        "artifacts": {
            "selection_dev": {"path": str(dev_file.resolve()), "sha256": sha256_file(dev_file), "rows": len(split["dev"]["ids"])},
            "warmup_pool": warmup_pool,
            "candidate_pool": candidate_pool,
        },
    }
    manifest["split_id"] = digest(manifest)
    write_json(output / "split.json", manifest)
    return manifest


def verify(manifest_path, pool_dir=None, candidate_pool_dir=None):
    from .common import read_json

    manifest = read_json(manifest_path)
    if manifest.get("schema") != SCHEMA:
        raise BaselineError(Codes.INTEGRITY, "Unsupported split manifest", path=str(manifest_path))
    if digest({k: v for k, v in manifest.items() if k != "split_id"}) != manifest.get("split_id"):
        raise BaselineError(Codes.INTEGRITY, "Split manifest was modified")
    dev = set(manifest["dev"]["ids"])
    warm = set(manifest["warmup"]["ids"])
    candidate = set(manifest["candidate"]["ids"])
    if dev & warm or dev & candidate or warm & candidate:
        raise BaselineError(Codes.INTEGRITY, "Split roles overlap")
    dev_q = set(manifest["dev"]["questions"])
    warm_q = set(manifest["warmup"].get("questions", []))
    cand_q = set(manifest["candidate"].get("questions", []))
    if dev_q & warm_q or dev_q & cand_q or warm_q & cand_q:
        raise BaselineError(Codes.INTEGRITY, "Split roles share a question hash")
    if manifest.get("family_disjoint"):
        dev_f = set(manifest["dev"]["families"])
        warm_f = set(manifest["warmup"].get("families", []))
        cand_f = set(manifest["candidate"].get("families", []))
        if dev_f & warm_f or dev_f & cand_f:
            raise BaselineError(Codes.INTEGRITY, "Split roles share a source family")
        if not manifest.get("allow_family_relaxation") and warm_f & cand_f:
            raise BaselineError(Codes.INTEGRITY, "Split roles share a source family")
    if len(dev) != len(manifest["dev"]["ids"]) or len(candidate) != len(manifest["candidate"]["ids"]):
        raise BaselineError(Codes.INTEGRITY, "Split contains duplicate IDs")
    if pool_dir is not None:
        pool = PoolView.load(pool_dir)
        if pool.fingerprint() != manifest["pool_fingerprint"]:
            raise BaselineError(Codes.STALE_CACHE, "Split belongs to another pool")
        if set(pool.ids) != dev | warm | candidate:
            raise BaselineError(Codes.INTEGRITY, "Split does not partition the pool")
    if candidate_pool_dir is not None:
        candidate_pool = PoolView.load(candidate_pool_dir)
        if set(candidate_pool.ids) & (dev | warm):
            raise BaselineError(Codes.INTEGRITY, "Candidate pool contains a development or warmup row")
        if set(candidate_pool.ids) != candidate:
            raise BaselineError(Codes.INTEGRITY, "Candidate pool does not match the split")
        if any(example.question_hash in (dev_q | warm_q) for example in candidate_pool.examples()):
            raise BaselineError(Codes.INTEGRITY, "Candidate pool contains a sibling of a development/warmup question")
        if manifest.get("family_disjoint"):
            families = {_family(example) for example in candidate_pool.examples()}
            if families & (dev_f | (set() if manifest.get("allow_family_relaxation") else warm_f)):
                raise BaselineError(Codes.INTEGRITY, "Candidate pool shares a forbidden source family")
    return manifest
