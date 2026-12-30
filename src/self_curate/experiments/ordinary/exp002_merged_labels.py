"""Site consumer for the merged Coding8 / IF6 label bundle.

The legacy ``labels_apply`` contract is intentionally rejected for this bundle:
it fixes the old skill catalog and does not verify source/context identity.
This module is the explicit opt-in consumer for ``exp002-coding8-if6-v1``.

It is deterministic CPU code: no API call, no model download, no dataset
download.  It validates the published bundle manifest and hashes, maps the
pool by (id, content_hash, source, context_hash) rather than by row position,
preserves needs_review/empty/exclusions, keeps IF ``task_*`` labels as a
separate dimension, emits a versioned skill catalog/prompt table and a
per-skill development plan, and writes an audit summary.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, sha, write

BUNDLE_SCHEMA = "exp002-merged-label-bundle-v1"
CATALOG_SCHEMA = "exp002-merged-skill-catalog-v1"
DEFAULT_CONFIG = "configs/ordinary/exp002_merged_skills_v1.json"
DEFAULT_SOURCE_TAXONOMY = "configs/ordinary/exp002_label_taxonomy.json"


class MergedLabelError(ValueError):
    """Raised when label identity, version, coverage or joins do not verify."""


def _file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read_gz_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _repo_root():
    return Path(__file__).resolve().parents[4]


def _context_hash(record):
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise MergedLabelError("Pool record lacks a complete dialogue: " + str(record.get("id")))
    return digest(messages[:-1])


def load_merge_config(path=None):
    path = Path(path) if path else _repo_root() / DEFAULT_CONFIG
    config = read(path)
    if config.get("schema") != "exp002-merged-skills-v1":
        raise MergedLabelError("Unsupported merge config schema")
    if not config.get("version") or not isinstance(config.get("domains"), dict):
        raise MergedLabelError("Merge config lacks version/domain definitions")
    return config, sha(path)


def legacy_guard(annotations):
    """Explicitly refuse a merged bundle/annotation in the legacy adapter."""
    text = str(annotations)
    if text.lower().endswith(".zip") or "exp002-coding8-if6-v1" in text:
        raise MergedLabelError(
            "Merged label bundle requires exp002_merged_labels consumer; "
            "legacy labels_apply only consumes ordinary-skills-v2 raw annotations")
    path = Path(annotations)
    if path.is_dir() and (path / "manifest.json").is_file():
        manifest = read(path / "manifest.json")
        if manifest.get("schema") == BUNDLE_SCHEMA:
            raise MergedLabelError(
                "Merged label bundle manifest detected; use exp002_merged_labels; "
                "legacy labels_apply cannot consume exp002-coding8-if6-v1")
    if path.is_file():
        if path.suffix == ".gz":
            rows = _read_gz_jsonl(path)
        else:
            rows = _read_jsonl(path)
        for row in rows[:50]:
            if str(row.get("label_version") or "").startswith("exp002-coding8-if6-v"):
                raise MergedLabelError(
                    "Merged label version detected; legacy labels_apply cannot consume it")
    return True


def validate_bundle(bundle_dir, *, domain, merge_config=None, merge_config_path=None,
                    source_taxonomy_path=None):
    source_taxonomy_path = (Path(source_taxonomy_path) if source_taxonomy_path else
                            _repo_root() / DEFAULT_SOURCE_TAXONOMY)
    """Validate manifest, files, catalog and source identity (no join yet)."""
    root = Path(bundle_dir)
    if not root.is_dir():
        raise MergedLabelError("Merged label bundle directory is missing: " + str(root))
    config_path = Path(merge_config_path) if merge_config_path else _repo_root() / DEFAULT_CONFIG
    config = merge_config if merge_config is not None else read(config_path)
    config_hash = digest(config)
    taxonomy = read(source_taxonomy_path)
    manifest = read(root / "manifest.json")
    if manifest.get("schema") != BUNDLE_SCHEMA:
        raise MergedLabelError("Unsupported merged label bundle schema")
    if manifest.get("version") != config["version"]:
        raise MergedLabelError("Bundle version differs from merge config version")
    if manifest.get("domain") != domain:
        raise MergedLabelError("Bundle domain differs from requested domain")
    if manifest.get("merge_config_hash") != config_hash:
        raise MergedLabelError("Bundle merge_config_hash differs from merge config")
    if config.get("source_taxonomy_version") != taxonomy.get("version"):
        raise MergedLabelError("Merge config source taxonomy version differs")
    defn = config["domains"][domain]
    mapping, definitions = defn["mapping"], defn["definitions"]
    if (set(mapping) != set(taxonomy["domains"][domain]["allowed_skills"])
            or set(mapping.values()) != set(definitions)):
        raise MergedLabelError("Merge config mapping/definitions differ from source taxonomy")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise MergedLabelError("Bundle manifest lacks files table")
    actual = {p.name for p in root.iterdir() if p.is_file() and p.name != "manifest.json"}
    if set(files) != actual:
        raise MergedLabelError("Bundle file set differs from manifest: "
                               + str(sorted(set(files) ^ actual)))
    for name, meta in files.items():
        path = root / name
        if not isinstance(meta, dict) or path.stat().st_size != meta.get("bytes"):
            raise MergedLabelError("Bundle file size differs: " + name)
        if _file_hash(path) != meta.get("sha256"):
            raise MergedLabelError("Bundle file SHA-256 differs: " + name)
    required_files = {"labels.jsonl.gz", "skills.json", "merge-config.json",
                      "source-taxonomy.json", "source-bindings.json", "summary.json",
                      "exclusions.json", "README.txt"}
    missing = sorted(required_files - actual)
    if missing:
        raise MergedLabelError("Bundle is missing required files: " + str(missing))
    if read(root / "merge-config.json") != config:
        raise MergedLabelError("Bundle embedded merge-config differs from authoritative config")
    if read(root / "source-taxonomy.json") != taxonomy:
        raise MergedLabelError("Bundle embedded source taxonomy differs from authoritative taxonomy")
    catalog = read(root / "skills.json")
    if catalog.get("schema") != CATALOG_SCHEMA or catalog.get("version") != config["version"]:
        raise MergedLabelError("Bundle skill catalog schema/version differs")
    if catalog.get("domain") != domain or catalog.get("definitions") != definitions:
        raise MergedLabelError("Bundle skill catalog definitions differ from merge config")
    if catalog.get("version") != manifest.get("version"):
        raise MergedLabelError("Bundle catalog version differs from manifest")
    rows = _read_gz_jsonl(root / "labels.jsonl.gz")
    exclusions = read(root / "exclusions.json")
    if not isinstance(exclusions, list):
        raise MergedLabelError("Bundle exclusions must be a list")
    summary = read(root / "summary.json")
    if summary.get("total") != manifest.get("total"):
        raise MergedLabelError("Bundle summary total differs from manifest")
    if summary.get("exported", summary.get("labeled")) != len(rows):
        raise MergedLabelError("Bundle summary exported/labeled differs from labels rows")
    if summary.get("excluded") != len(exclusions):
        raise MergedLabelError("Bundle summary excluded differs from exclusions rows")
    if bool(summary.get("complete")) != bool(manifest.get("complete")):
        raise MergedLabelError("Bundle summary/manifest complete flag differs")
    if len(rows) + len(exclusions) != manifest.get("total"):
        raise MergedLabelError("Bundle exported + excluded does not cover total rows")
    _validate_label_rows(rows, domain=domain, config=config, taxonomy=taxonomy,
                         definitions=definitions, merge_config_hash=config_hash,
                         taxonomy_hash=digest(taxonomy), kind="constraint")
    for row in exclusions:
        for key in ("id", "content_hash", "source", "context_hash"):
            if not row.get(key):
                raise MergedLabelError("Exclusion record lacks identity field: " + key)
    task_rows, task_summary = [], None
    task_files = sorted(name for name in actual if name.startswith("if-task-"))
    if task_files:
        if domain != "if":
            raise MergedLabelError("IF task archive files are only valid for the if domain")
        required_task = {"if-task-labels.jsonl.gz", "if-task-taxonomy.json",
                         "if-task-exclusions.json", "if-task-binding.json",
                         "if-task-summary.json"}
        if not required_task.issubset(actual):
            raise MergedLabelError("IF task files are incomplete: "
                                   + str(sorted(required_task - actual)))
        task_taxonomy = read(root / "if-task-taxonomy.json")
        task_rows = _read_gz_jsonl(root / "if-task-labels.jsonl.gz")
        task_summary = read(root / "if-task-summary.json")
        task_exclusions = read(root / "if-task-exclusions.json")
        task_binding = read(root / "if-task-binding.json")
        if task_binding.get("domain") != "if" or not task_binding.get("taxonomy_hash"):
            raise MergedLabelError("IF task binding is invalid")
        if task_summary.get("labeled") != len(task_rows):
            raise MergedLabelError("IF task summary/label count differs")
        if task_summary.get("excluded") != len(task_exclusions):
            raise MergedLabelError("IF task summary/exclusion count differs")
        if task_summary.get("training_eligible") is not False \
                or task_summary.get("selection_eligible") is not False:
            raise MergedLabelError("IF task labels must remain ineligible for training/selection")
        task_allowed = set((task_taxonomy.get("domains", {}).get("if") or {}).get("allowed_skills") or ())
        if not task_allowed:
            raise MergedLabelError("IF task taxonomy lacks allowed_skills")
        _validate_label_rows(task_rows, domain="if", config=config, taxonomy=task_taxonomy,
                             definitions={s: "" for s in task_allowed}, merge_config_hash=None,
                             taxonomy_hash=digest(task_taxonomy), kind="task",
                             allowed_skills=task_allowed)
        if manifest.get("task_annotation_complete") != task_summary.get("complete"):
            raise MergedLabelError("Manifest/summary task_annotation_complete differs")
    return {
        "root": root, "manifest": manifest, "config": config,
        "config_hash": config_hash, "taxonomy": taxonomy, "taxonomy_hash": digest(taxonomy),
        "catalog": catalog, "rows": rows, "exclusions": exclusions, "summary": summary,
        "task_rows": task_rows, "task_summary": task_summary,
        "definitions": definitions, "mapping": mapping,
    }


def _validate_label_rows(rows, *, domain, config, taxonomy, definitions,
                         merge_config_hash, taxonomy_hash, kind, allowed_skills=None):
    allowed = set(allowed_skills if allowed_skills is not None else definitions)
    source_taxonomy = taxonomy["domains"][domain]
    allowed_source = set(source_taxonomy.get("allowed_skills") or ())
    mapping = config["domains"][domain]["mapping"]
    seen = set()
    for row in rows:
        data_id = row.get("id")
        if not isinstance(data_id, str) or not data_id:
            raise MergedLabelError(kind + " label row lacks string ID")
        if data_id in seen:
            raise MergedLabelError(kind + " label rows contain duplicate IDs")
        seen.add(data_id)
        for key in ("content_hash", "source", "context_hash"):
            if not row.get(key):
                raise MergedLabelError(kind + " label row lacks identity field: " + key)
        if row.get("domain") != domain:
            raise MergedLabelError(kind + " label row domain differs")
        if kind == "constraint":
            if row.get("label_version") != config["version"]:
                raise MergedLabelError("Constraint label row version differs: " + data_id)
            skills = row.get("skills")
            if not isinstance(skills, list) or skills != sorted(set(skills)):
                raise MergedLabelError("Constraint skills must be sorted unique list: " + data_id)
            if set(skills) - allowed:
                raise MergedLabelError("Constraint skills outside catalog: " + data_id)
            original = row.get("original_skills")
            if not isinstance(original, list) or len(original) != len(set(original)):
                raise MergedLabelError("original_skills must be a unique list: " + data_id)
            if set(original) - allowed_source:
                raise MergedLabelError("original_skills outside source taxonomy: " + data_id)
            if sorted({mapping[s] for s in original}) != skills:
                raise MergedLabelError("Merged skills do not match mapping of originals: " + data_id)
            status = ("needs_review" if row.get("needs_review") else
                      "labeled" if skills else "unlabelable")
            if row.get("status") != status:
                raise MergedLabelError("Label status inconsistent with skills/review: " + data_id)
            if row.get("training_eligible") is not (status == "labeled"):
                raise MergedLabelError("training_eligible inconsistent with status: " + data_id)
            provenance = row.get("provenance") or {}
            if provenance.get("merge_config_hash") != merge_config_hash:
                raise MergedLabelError("Label provenance merge_config_hash differs: " + data_id)
            if provenance.get("source_taxonomy_hash") != taxonomy_hash:
                raise MergedLabelError("Label provenance source_taxonomy_hash differs: " + data_id)
        else:
            if row.get("label_version") is None:
                raise MergedLabelError("Task label row lacks version")
            skills = row.get("skills")
            if not isinstance(skills, list) or skills != sorted(set(skills)):
                raise MergedLabelError("Task skills must be sorted unique list: " + data_id)
            if set(skills) - allowed:
                raise MergedLabelError("Task skills outside task taxonomy: " + data_id)
            if row.get("training_eligible") is not False \
                    or row.get("selection_eligible") is not False:
                raise MergedLabelError("Task labels must be training/selection ineligible")


def _pool_rows(index_path, records_path):
    index = _read_jsonl(index_path)
    records = _read_jsonl(records_path)
    if len(index) != len(records):
        raise MergedLabelError("Pool index/records length differ")
    index_by_id = {}
    for row in index:
        data_id = row.get("id")
        if not isinstance(data_id, str) or not data_id or data_id in index_by_id:
            raise MergedLabelError("Pool index IDs invalid/duplicate")
        index_by_id[data_id] = row
    parsed = []
    seen = set()
    for record in records:
        data_id = record.get("id")
        if not isinstance(data_id, str) or not data_id or data_id in seen:
            raise MergedLabelError("Pool record IDs invalid/duplicate")
        seen.add(data_id)
        entry = index_by_id.get(data_id)
        if entry is None:
            raise MergedLabelError("Pool record missing from index: " + data_id)
        for key in ("id", "content_hash", "source"):
            if entry.get(key) != record.get(key):
                raise MergedLabelError("Pool index/record identity mismatch: " + data_id)
        parsed.append((record, _context_hash(record)))
    if seen != set(index_by_id):
        raise MergedLabelError("Pool index IDs not present in canonical records")
    return parsed, digest(index), digest(records)


def consume_bundle(*, bundle_dir, index_path, records_path, output,
                   domain, merge_config_path=None, source_taxonomy_path=None,
                   dev_per_skill=20, seed=42, skills=None, benchmark_ids=(),
                   exclude_task_only=True, allow_incomplete=False):
    """Join bundle to the canonical pool and publish a new immutable labeled pool."""
    checked = validate_bundle(bundle_dir, domain=domain,
                              merge_config_path=merge_config_path,
                              source_taxonomy_path=source_taxonomy_path)
    # Note: production defaults to repo taxonomy; fixtures may pass an explicit
    # identical-contract path, recorded in the audit below.
    manifest = checked["manifest"]
    output = Path(output)
    if output.exists():
        raise FileExistsError("Merged label consumer output is immutable: " + str(output))
    parsed, index_hash, records_hash = _pool_rows(index_path, records_path)
    if manifest.get("source_index_hash") != index_hash:
        raise MergedLabelError("Bundle source_index_hash differs from actual index")
    if manifest.get("source_records_hash") != records_hash:
        raise MergedLabelError("Bundle source_records_hash differs from actual records")
    if not manifest.get("complete") and not allow_incomplete:
        raise MergedLabelError(
            "Bundle complete=false; pass explicit allow_incomplete with recorded exclusions")
    labels = {row["id"]: row for row in checked["rows"]}
    exclusions = {row["id"]: row for row in checked["exclusions"]}
    if set(labels) & set(exclusions):
        raise MergedLabelError("ID appears in both labels and exclusions")
    task = {row["id"]: row for row in checked["task_rows"]}
    task_excluded_path = checked["root"] / "if-task-exclusions.json"
    task_excluded = ({row["id"] for row in read(task_excluded_path)}
                     if task_excluded_path.is_file() else set())
    all_bundle_ids = set(labels) | set(exclusions)
    pool_ids = {record["id"] for record, _ctx in parsed}
    if all_bundle_ids - pool_ids:
        raise MergedLabelError("Bundle has IDs absent from the pool")
    if pool_ids - all_bundle_ids:
        raise MergedLabelError("Pool IDs have no bundle label or exclusion entry")
    for data_id, row in labels.items():
        ctx = None
        # context identity is verified in the join loop below; keep pre-check cheap
        if row["id"] in task and row["skills"]:
            raise MergedLabelError("Task rows must correspond to empty constraint labels: " + data_id)
    if task:
        for data_id in task:
            if data_id not in labels or labels[data_id]["skills"]:
                raise MergedLabelError("Task row lacks empty original constraint label: " + data_id)
        allowed_task = {r["id"] for r in checked["task_rows"]} | task_excluded
        if task_excluded and not allowed_task.issubset(set(task)):
            # excluded task ids are still in the task archive subset; they need an empty original label
            for data_id in task_excluded:
                if data_id not in labels or labels[data_id]["skills"]:
                    raise MergedLabelError("Task exclusion lacks empty original label: " + data_id)
    output_rows = []
    stats = Counter()
    skill_counts = Counter()
    original_counts = Counter()
    excluded_training_ids = []
    task_only_ids = []
    warnings = []
    for record, ctx in parsed:
        data_id = record["id"]
        row = dict(record)
        if data_id in exclusions:
            entry = exclusions[data_id]
            if (entry["content_hash"] != record.get("content_hash")
                    or entry["source"] != record.get("source")
                    or entry["context_hash"] != ctx):
                raise MergedLabelError("Exclusion identity differs from pool record: " + data_id)
            row.update({
                "skills": [], "original_skills": [], "label_status": "excluded_no_valid_label",
                "label_version": checked["config"]["version"], "needs_review": True,
                "training_eligible": False, "selection_eligible": False,
                "exclusion_reason": "no_valid_original_label",
                "label_bundle_manifest_hash": digest(manifest),
            })
            stats["excluded_no_valid_label"] += 1
            excluded_training_ids.append(data_id)
        else:
            label = labels[data_id]
            if (label["content_hash"] != record.get("content_hash")
                    or label["source"] != record.get("source")
                    or label["context_hash"] != ctx):
                raise MergedLabelError("Label identity differs from pool record: " + data_id)
            row.update({
                "skills": list(label["skills"]),
                "original_skills": list(label["original_skills"]),
                "label_version": label["label_version"],
                "label_status": label["status"],
                "needs_review": bool(label["needs_review"]),
                "task_intent": label.get("task_intent"),
                "label_provenance": dict(label.get("provenance") or {}),
                "label_bundle_manifest_hash": digest(manifest),
                "label_domain": domain,
            })
            if data_id in task:
                trow = task[data_id]
                if trow["content_hash"] != record.get("content_hash") \
                        or trow["source"] != record.get("source") \
                        or trow["context_hash"] != ctx:
                    raise MergedLabelError("Task label identity differs from pool: " + data_id)
                if exclude_task_only:
                    row.update({
                        "if_task_skills": list(trow["skills"]),
                        "if_task_needs_review": bool(trow.get("needs_review")),
                        "if_task_provenance": dict(trow.get("provenance") or {}),
                        "training_eligible": False, "selection_eligible": False,
                        "label_status": "if_task_only_excluded",
                        "exclusion_reason": "if_task_only_empty_constraint",
                    })
                    stats["task_only_excluded"] += 1
                    task_only_ids.append(data_id)
                    excluded_training_ids.append(data_id)
                else:
                    row.update({
                        "if_task_skills": list(trow["skills"]),
                        "if_task_needs_review": bool(trow.get("needs_review")),
                        "training_eligible": bool(label["training_eligible"]),
                        "selection_eligible": bool(label["training_eligible"]),
                    })
                    stats["task_only_preserved_explicit_opt_in"] += 1
            else:
                row.update({
                    "training_eligible": bool(label["training_eligible"]),
                    "selection_eligible": bool(label["training_eligible"]),
                })
            if label["skills"]:
                skill_counts.update(label["skills"])
            original_counts.update(label["original_skills"])
            if label["status"] == "unlabelable":
                stats["empty_constraint"] += 1
            elif label["status"] == "needs_review":
                stats["needs_review"] += 1
            else:
                stats["labeled"] += 1
        if not row["training_eligible"] and data_id not in excluded_training_ids:
            excluded_training_ids.append(data_id)
        output_rows.append(row)
    # Skill catalog version, prompt table and dev plan all use the same version.
    definitions = checked["definitions"]
    requested_skills = list(skills) if skills is not None else list(definitions)
    unknown = [s for s in requested_skills if s not in definitions]
    if unknown:
        raise MergedLabelError("Requested skills are outside merged catalog: " + str(unknown))
    eligible_rows = [row for row in output_rows
                     if row["training_eligible"] and not row["needs_review"]
                     and row["skills"] and row["id"] not in set(benchmark_ids)]
    from self_curate.experiments.ordinary.framework_skill_protocol import select_skill_dev, validate_label_rows
    dev = select_skill_dev(eligible_rows, skills=requested_skills, per_skill=dev_per_skill,
                           train_excluded_ids=(), benchmark_ids=benchmark_ids, seed=seed)
    if dev["gaps"]:
        warnings.append({"dev_gaps": dev["gaps"]})
    label_validation = validate_label_rows(eligible_rows, required_skills=requested_skills)
    prompt_table = [{
        "skill": skill, "definition": definitions[skill],
        "version": checked["config"]["version"], "domain": domain,
        "training_rows": sum(1 for row in eligible_rows if skill in row["skills"]),
        "dev_rows": len(dev["skill_ids"].get(skill, [])),
        "dev_gap": skill in dev["gaps"],
    } for skill in requested_skills]
    output.mkdir(parents=True)
    with (output / "pool.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in output_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    catalog_out = {
        "schema": CATALOG_SCHEMA, "version": checked["config"]["version"], "domain": domain,
        "definitions": definitions, "requested_skills": requested_skills,
        "prompt_skill_table": prompt_table, "multi_label": True,
        "merge_config_hash": checked["config_hash"],
        "source_taxonomy_hash": checked["taxonomy_hash"],
        "bundle_manifest_hash": digest(manifest),
    }
    write(output / "skill-catalog.json", catalog_out)
    write(output / "dev-plan.json", {
        "schema": "exp002-merged-dev-plan-v1", "version": checked["config"]["version"],
        "domain": domain, "per_skill": dev_per_skill, "seed": seed,
        "skills": requested_skills, "skill_ids": dev["skill_ids"],
        "gaps": dev["gaps"], "unique_tasks": dev["unique_tasks"],
        "identity": dev["identity"], "source_rows": len(eligible_rows),
    })
    write(output / "audit.json", {
        "schema": "exp002-merged-label-consumer-audit-v1",
        "version": checked["config"]["version"], "domain": domain,
        "bundle_manifest_hash": digest(manifest),
        "merge_config_hash": checked["config_hash"],
        "source_taxonomy_hash": checked["taxonomy_hash"],
        "source_taxonomy_path": str(Path(source_taxonomy_path).resolve())
        if source_taxonomy_path else DEFAULT_SOURCE_TAXONOMY,
        "source_index_hash": index_hash, "source_records_hash": records_hash,
        "join_key": "id+content_hash+source+context_hash",
        "total_pool_rows": len(output_rows),
        "counts": dict(sorted(stats.items())),
        "skill_counts": {s: skill_counts.get(s, 0) for s in definitions},
        "original_skill_counts": dict(sorted(original_counts.items())),
        "training_eligible": sum(1 for row in output_rows
                                  if row["training_eligible"] and not row["needs_review"]
                                  and row["skills"]),
        "selection_eligible": sum(1 for row in output_rows if row.get("selection_eligible")),
        "excluded_training_ids": excluded_training_ids,
        "task_only_excluded_ids": task_only_ids,
        "dev_gaps": dev["gaps"], "warnings": warnings,
        "label_validation": {k: label_validation[k] for k in
                             ("rows", "unique_ids", "unique_question_hashes",
                              "missing_skills", "label_status", "join_key")},
        "skill_prompt_table_version": checked["config"]["version"],
        "legacy_consumer_rejected": True,
        "not_quality_approval": True,
    })
    manifest_out = {
        "schema": "exp002-merged-label-consumed-pool-v1",
        "version": checked["config"]["version"], "domain": domain,
        "source_index_hash": index_hash, "source_records_hash": records_hash,
        "bundle_manifest_hash": digest(manifest),
        "merge_config_hash": checked["config_hash"],
        "skill_catalog_sha256": sha(output / "skill-catalog.json"),
        "dev_plan_sha256": sha(output / "dev-plan.json"),
        "pool_sha256": sha(output / "pool.jsonl"),
        "rows": len(output_rows),
        "training_eligible": sum(1 for row in output_rows
                                  if row["training_eligible"] and not row["needs_review"]
                                  and row["skills"]),
        "label_version": checked["config"]["version"],
    }
    write(output / "manifest.json", manifest_out)
    return {"audit": read(output / "audit.json"), "manifest": manifest_out,
            "warnings": warnings, "output": str(output.resolve())}


def validate_framework_rows(rows, *, skills, source_path=None):
    """Keep framework label rows, skill catalog and dev plan on one version."""
    versions = {str(row.get("label_version")) for row in rows if row.get("label_version")}
    if len(versions) > 1:
        raise MergedLabelError("Framework rows mix label versions: " + str(sorted(versions)))
    if not versions:
        return None
    version = next(iter(versions))
    if version.startswith("exp002-coding8-if6-"):
        catalog_path = None
        if source_path:
            candidate = Path(source_path).parent / "skill-catalog.json"
            if candidate.is_file():
                catalog_path = candidate
        if catalog_path is None:
            raise MergedLabelError("Merged label rows require skill-catalog.json in pool dir")
        catalog = read(catalog_path)
        if catalog.get("version") != version:
            raise MergedLabelError("Framework rows and skill catalog versions differ")
        unknown = [skill for skill in skills if skill not in (catalog.get("definitions") or {})]
        if unknown:
            raise MergedLabelError("Framework skills outside merged catalog: " + str(unknown))
    return version


def validate_consumed_pool(pool_dir, *, expected_version=None):
    """Minimal independent structural check for downstream framework/bundle use."""
    root = Path(pool_dir)
    manifest = read(root / "manifest.json")
    if manifest.get("schema") != "exp002-merged-label-consumed-pool-v1":
        raise MergedLabelError("Not a consumed merged-label pool")
    if sha(root / "pool.jsonl") != manifest.get("pool_sha256"):
        raise MergedLabelError("Consumed merged pool changed")
    if sha(root / "skill-catalog.json") != manifest.get("skill_catalog_sha256"):
        raise MergedLabelError("Consumed skill catalog changed")
    if sha(root / "dev-plan.json") != manifest.get("dev_plan_sha256"):
        raise MergedLabelError("Consumed dev plan changed")
    catalog = read(root / "skill-catalog.json")
    if expected_version and catalog.get("version") != expected_version:
        raise MergedLabelError("Consumed catalog version differs from expected")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("consume")
    p.add_argument("--bundle", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--domain", choices=("coding", "if"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--merge-config")
    p.add_argument("--source-taxonomy")
    p.add_argument("--dev-per-skill", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skill", action="append")
    p.add_argument("--benchmark-id", action="append", default=[])
    p.add_argument("--include-task-only", action="store_true",
                   help="Explicit opt-in only; default excludes IF task-only empty rows")
    p.add_argument("--allow-incomplete", action="store_true")
    v = sub.add_parser("validate")
    v.add_argument("--pool", required=True)
    v.add_argument("--version")
    args = parser.parse_args(argv)
    if args.command == "validate":
        print(json.dumps(validate_consumed_pool(args.pool, expected_version=args.version),
                         ensure_ascii=False, indent=2))
        return 0
    result = consume_bundle(
        bundle_dir=args.bundle, index_path=args.index, records_path=args.records,
        output=args.output, domain=args.domain, merge_config_path=args.merge_config,
        source_taxonomy_path=args.source_taxonomy, dev_per_skill=args.dev_per_skill,
        seed=args.seed, skills=args.skill, benchmark_ids=tuple(args.benchmark_id),
        exclude_task_only=not args.include_task_only, allow_incomplete=args.allow_incomplete)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
