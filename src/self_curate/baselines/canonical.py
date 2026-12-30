"""Canonical export of a frozen pool (handoff §3.1).

The exporter *copies* prompt/answer text; it never generates, rewrites or
replaces an answer.  IDs stay the pool's content-derived IDs.  A verifier is
referenced only when a verifier artifact actually exists; otherwise the field is
explicitly null with a reason instead of a fabricated path.

Output (immutable; refuses to overwrite):

    canonical.jsonl        one canonical record per training row
    canonical_manifest.json  schema, counts, group map, verifier coverage, hashes
"""

from __future__ import annotations

from pathlib import Path

from .common import digest, read_json, sha256_file, write_json, write_jsonl
from .data import PoolView
from .errors import BaselineError, Codes

SCHEMA = "baseline-canonical-record-v1"
MANIFEST_SCHEMA = "baseline-canonical-manifest-v1"

FORBIDDEN_METADATA = ("image", "images", "audio", "video", "multimodal", "attachments")


class VerifierRegistry:
    """Map a sample ID to a verifier file that exists on disk.

    The registry never invents a path.  A missing verifier is reported as
    ``not_materialized`` so code/math/IF coverage is visible instead of implied.
    """

    def __init__(self, root=None):
        self.root = Path(root) if root else None

    def lookup(self, domain, sample_id, question_hash):
        if self.root is None:
            return None, "no_registry", None
        candidates = [
            self.root / domain / f"{sample_id}.json",
            self.root / domain / f"{question_hash}.json",
        ]
        for path in candidates:
            if path.is_file():
                return str(path.relative_to(self.root)).replace("\\", "/"), "materialized", sha256_file(path)
        return None, "not_materialized", None


def _check_metadata(example):
    metadata = example.metadata or {}
    for key in FORBIDDEN_METADATA:
        value = metadata.get(key)
        if value:
            raise BaselineError(
                Codes.INVALID_POOL,
                "Unsupported multimodal/schema field; refuse instead of dropping it",
                sample_id=example.sample_id,
                field=key,
            )
    if metadata.get("image_required"):
        raise BaselineError(
            Codes.INVALID_POOL,
            "Image-required sample cannot enter a text-only baseline",
            sample_id=example.sample_id,
        )


def canonical_records(pool: PoolView, verifiers: VerifierRegistry):
    records, groups, coverage = [], {}, {"materialized": 0, "not_materialized": 0, "no_registry": 0}
    for example in pool.examples():
        _check_metadata(example)
        ref, status, verifier_sha = verifiers.lookup(example.domain, example.sample_id, example.question_hash)
        coverage[status] = coverage.get(status, 0) + 1
        group_id = f"{example.domain}:{example.question_hash}"
        groups.setdefault(group_id, []).append(example.sample_id)
        record = {
            "schema": SCHEMA,
            "sample_id": example.sample_id,
            "problem_group_id": group_id,
            "domain": example.domain,
            "split": "train_pool",
            "messages": (
                [{"role": role, "content": content}
                 for role, content in example.messages]
                if example.messages else
                [{"role": "user", "content": example.prompt},
                 {"role": "assistant", "content": example.answer}]
            ),
            "source": example.source,
            "metadata": {
                **example.metadata,
                "skills": list(example.skills),
                "question_hash": example.question_hash,
                "answer_tokens": example.answer_tokens,
                "prompt_tokens": example.prompt_tokens,
            },
            "verifier_ref": ref,
            "verifier_status": status,
            "verifier_sha256": verifier_sha,
            "content_hash": example.content_hash,
            "record_hash": digest(
                {
                    "sample_id": example.sample_id,
                    "prompt": example.prompt,
                    "answer": example.answer,
                    "content_hash": example.content_hash,
                }
            ),
        }
        records.append(record)
    return records, groups, coverage


def export(pool_dir, output_dir, *, verifier_root=None, domains_per_skill=None):
    pool = PoolView.load(pool_dir)
    output = Path(output_dir)
    if (output / "canonical_manifest.json").exists() or (output / "canonical.jsonl").exists():
        raise BaselineError(
            Codes.INTEGRITY,
            "Canonical output already exists; canonical pools are immutable",
            path=str(output),
        )
    output.mkdir(parents=True, exist_ok=True)
    records, groups, coverage = canonical_records(pool, VerifierRegistry(verifier_root))
    write_jsonl(output / "canonical.jsonl", records)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "domain": pool.domain,
        "rows": len(records),
        "problem_groups": len(groups),
        "group_index": {group: ids for group, ids in sorted(groups.items())},
        "skills": sorted({skill for example in pool.examples() for skill in example.skills}),
        "splits": {"train_pool": len(records)},
        "source_pool": {
            "path": str(pool.root),
            "fingerprint": pool.fingerprint(),
            "pool_sha256": pool.manifest.get("pool_sha256"),
            "manifest_synthetic": pool.manifest.get("synthetic_fixture"),
        },
        "verifier_coverage": coverage,
        "verifier_registry": str(verifier_root) if verifier_root else None,
        "policy": {
            "answers_rewritten": False,
            "generation": False,
            "multimodal": "rejected",
            "id_source": "pool content-derived id (domain + question hash)",
        },
        "artifacts": {"canonical.jsonl": {"sha256": sha256_file(output / "canonical.jsonl")}},
    }
    manifest["canonical_id"] = digest(
        {"artifact": manifest["artifacts"]["canonical.jsonl"]["sha256"], "rows": len(records)}
    )
    write_json(output / "canonical_manifest.json", manifest)
    return manifest


def verify(output_dir):
    root = Path(output_dir)
    manifest = read_json(root / "canonical_manifest.json")
    artifact = manifest.get("artifacts", {}).get("canonical.jsonl")
    if not artifact or sha256_file(root / "canonical.jsonl") != artifact.get("sha256"):
        raise BaselineError(Codes.INTEGRITY, "Canonical artifact checksum mismatch", path=str(root))
    if manifest.get("canonical_id") != digest(
        {"artifact": artifact["sha256"], "rows": manifest.get("rows")}
    ):
        raise BaselineError(Codes.INTEGRITY, "Canonical manifest identity mismatch", path=str(root))
    rows = manifest.get("rows")
    actual = sum(1 for _ in (root / "canonical.jsonl").open("rb"))
    if rows != actual:
        raise BaselineError(Codes.INTEGRITY, "Canonical row count mismatch", expected=rows, actual=actual)
    return manifest


def iter_records(output_dir):
    from .common import read_jsonl

    return read_jsonl(Path(output_dir) / "canonical.jsonl")


def record_digest(record):
    return digest(record)
