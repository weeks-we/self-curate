"""Hashing, canonical JSON and deterministic ordering shared by all methods.

The project already has ``self_curate.contracts.digest``; baselines keep a
local copy of the trivial primitives so that a baseline receipt can be verified
without importing the whole contracts package (and so that the hashing rule is
stable even if that package evolves).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from .errors import BaselineError, Codes


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path):
    rows = []
    text = Path(path).read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise BaselineError(Codes.INTEGRITY, "Blank JSONL row", path=str(path), line=number)
        rows.append(json.loads(line))
    return rows


def write_json(path: str | Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, canonical_json(value) + "\n")


def write_jsonl(path: str | Path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(canonical_json(row) + "\n" for row in rows)
    _atomic_write(path, payload)


def append_jsonl(path: str | Path, rows):
    """Append-only ledger semantics: an interrupted tail is observable, not repaired."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def _atomic_write(path: Path, payload: str):
    descriptor, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        # Antivirus/indexers can briefly hold the destination on Windows.
        # Retry publication only; never rewrite or duplicate the payload.
        import time
        for attempt in range(10):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.1)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def stable_key(seed, *parts) -> str:
    """Order-independent-of-input-order key: sha256(seed|part...)."""
    return hashlib.sha256(("|".join([str(seed), *map(str, parts)])).encode("utf-8")).hexdigest()


def seeded_order(ids, seed) -> list[str]:
    """Uniform permutation decided only by (seed, id); identical across models."""
    return sorted(ids, key=lambda sample_id: stable_key(seed, sample_id))


def finite_or_none(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise BaselineError(Codes.INVALID_SCORE, "Score is not a number", value=repr(value)) from exc
    return value if math.isfinite(value) else None


def floor_ratio(pool_size: int, ratio: float) -> int:
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise BaselineError(Codes.INVALID_CONFIG, "selection ratio must be numeric", value=repr(ratio))
    if not (0 < float(ratio) <= 1):
        raise BaselineError(Codes.INVALID_CONFIG, "selection ratio must lie in (0,1]", value=ratio)
    k = int(math.floor(pool_size * float(ratio)))
    if k < 1:
        raise BaselineError(
            Codes.INFEASIBLE_QUOTA,
            "Pool too small for the requested ratio",
            pool_size=pool_size,
            ratio=ratio,
        )
    return k


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    index = min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))
    return values[index]


def summarize_numbers(values) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "p50": None, "p95": None, "sum": 0}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "p50": quantile(values, 0.5),
        "p95": quantile(values, 0.95),
        "sum": sum(values),
    }
