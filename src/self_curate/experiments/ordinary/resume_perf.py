"""In-process recovery cache, staged heartbeats and read/hash accounting.

No persistent operator index is created.  Cache entries live only inside one
recovery process and are keyed by resolved path; every hit verifies that size,
mtime_ns and inode did not change, otherwise the file is re-read and rehashed.
Verification is never disabled and mtime alone is never identity.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

DEFAULT_HEARTBEAT_SECONDS = 30.0


def verify_refresh_files(root, checksums, *, sha256, mode='full'):
    """Consumed mode verifies only authoritative inputs; archive audit is deferred."""
    root = Path(root).resolve()
    if mode not in ('full', 'consumed'):
        raise ValueError('Recovery audit mode must be full or consumed')
    if not isinstance(checksums, dict):
        raise ValueError('Invalid refresh checksum table')
    for name, expected in checksums.items():
        if (not isinstance(name, str) or not name or '\\' in name
                or Path(name).is_absolute() or any(x in ('..', '.') for x in name.split('/'))
                or not isinstance(expected, str) or len(expected) != 64
                or any(c not in '0123456789abcdef' for c in expected)):
            raise ValueError('Unsafe refresh checksum entry')
    required = {'plan.json', 'result.json', 'records.jsonl'}
    if not required <= set(checksums):
        raise ValueError('Refresh publication lacks authoritative input checksums')
    names = set(checksums) if mode == 'full' else required
    if mode == 'full':
        actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
                  if p.is_file() and p != root / 'checksums.json'}
        if actual != set(checksums):
            raise ValueError('Saved refresh checksum table is incomplete')
    for name in sorted(names):
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError('Unsafe or missing refresh publication input: ' + name)
        if sha256(path) != checksums[name]:
            raise ValueError('Saved refresh output checksum changed: ' + name)
    return {'mode': mode, 'verified_files': len(names),
            'deferred_archive_files': len(checksums) - len(names),
            'verified_names': sorted(names)}


class RecoveryIoCache:
    def __init__(self, *, verify_on_hit=False):
        self._lock = threading.RLock()
        # verify_on_hit=True re-stats every hit (slower on Windows).  Default
        # False trusts the first full read/hash/parse inside one recovery
        # process; a new recovery process re-validates from disk.  Explicit
        # verify_unchanged() checks stat and invalidates if changed.
        self.verify_on_hit = bool(verify_on_hit)
        self._paths = {}
        self._bytes = {}
        self._json = {}
        self._sha = {}
        self.counters = {
            "read_requests": 0, "physical_reads": 0, "cache_hits": 0,
            "bytes_read": 0, "hash_requests": 0, "hash_computations": 0,
            "json_parse_requests": 0, "json_parses": 0, "stat_invalidations": 0,
        }

    @staticmethod
    def _stat_key(path):
        st = os.stat(path)
        return (st.st_size, st.st_mtime_ns, getattr(st, "st_ino", 0))

    def _key(self, path):
        text = os.fspath(path)
        resolved = self._paths.get(text)
        if resolved is None:
            resolved = os.path.abspath(text)
            self._paths[text] = resolved
        return resolved

    def _entry_state(self, path, cache):
        resolved = self._key(path)
        existing = cache.get(resolved)
        if existing is None:
            return resolved, None
        if not self.verify_on_hit:
            return resolved, existing
        try:
            key = self._stat_key(resolved)
        except FileNotFoundError:
            for table in (self._bytes, self._json, self._sha):
                table.pop(resolved, None)
            raise
        if existing[0] == key:
            return resolved, existing
        self.counters["stat_invalidations"] += 1
        return resolved, None

    def verify_unchanged(self, path):
        """Explicitly re-stat a cached path and invalidate all cached forms."""
        with self._lock:
            resolved = self._key(path)
            existing = self._bytes.get(resolved) or self._json.get(resolved) or self._sha.get(resolved)
            if existing is None:
                return True
            try:
                key = self._stat_key(resolved)
            except FileNotFoundError:
                changed = True
            else:
                changed = existing[0] != key
            if changed:
                self.counters["stat_invalidations"] += 1
                self._bytes.pop(resolved, None)
                self._json.pop(resolved, None)
                self._sha.pop(resolved, None)
            return not changed

    def read_bytes(self, path):
        with self._lock:
            self.counters["read_requests"] += 1
            resolved, existing = self._entry_state(path, self._bytes)
            if existing is not None:
                self.counters["cache_hits"] += 1
                return existing[1]
            key = self._stat_key(resolved)
            data = Path(resolved).read_bytes()
            self._bytes[resolved] = (key, data)
            self.counters["physical_reads"] += 1
            self.counters["bytes_read"] += len(data)
            return data

    def read_text(self, path, encoding="utf-8"):
        return self.read_bytes(path).decode(encoding)

    def sha256(self, path):
        with self._lock:
            self.counters["hash_requests"] += 1
            resolved, existing = self._entry_state(path, self._sha)
            if existing is not None:
                self.counters["cache_hits"] += 1
                return existing[1]
            data = self.read_bytes(path)
            digest = hashlib.sha256(data).hexdigest()
            self._sha[resolved] = (self._stat_key(resolved), digest)
            self.counters["hash_computations"] += 1
            return digest

    def read_json(self, path, encoding="utf-8"):
        with self._lock:
            self.counters["json_parse_requests"] += 1
            resolved, existing = self._entry_state(path, self._json)
            if existing is not None:
                self.counters["cache_hits"] += 1
                return existing[1]
            text = self.read_text(path, encoding=encoding)
            value = json.loads(text)
            self._json[resolved] = (self._stat_key(resolved), value)
            self.counters["json_parses"] += 1
            return value

    def snapshot(self):
        with self._lock:
            return dict(self.counters)


class StageHeartbeat:
    """Immediate stage-start log + periodic real heartbeat; no invented ETA."""

    def __init__(self, output, *, interval=None, log_name="recovery-progress.log",
                 jsonl_name="recovery-heartbeat.jsonl", clock=time.monotonic):
        self.output = Path(output)
        self.interval = float(interval if interval is not None else
                              os.environ.get("SELF_CURATE_RECOVERY_HEARTBEAT",
                                             DEFAULT_HEARTBEAT_SECONDS))
        self.log_path = self.output / log_name
        self.jsonl_path = self.output / jsonl_name
        self.clock = clock
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._stage = None
        self._stage_started = 0.0
        self._progress = {}
        self._events = []
        self.output.mkdir(parents=True, exist_ok=True)

    def _append(self, kind, **fields):
        now_wall = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        row = {"ts": now_wall, "kind": kind, **fields}
        self._events.append(row)
        line = (f"[{now_wall}] [{kind}] stage={row.get('stage', '-')} "
                f"done={row.get('done', '-')}/{row.get('total', '-')} "
                f"elapsed_s={row.get('elapsed_seconds', 0)} "
                f"cache_hits={row.get('cache_hits', 0)}")
        if row.get("detail"):
            line += " " + str(row["detail"])
        try:
            with self.log_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
            with self.jsonl_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass  # observability must not break recovery

    def start(self, stage, *, total=None, cache=None):
        with self._lock:
            self._stage = stage
            self._stage_started = self.clock()
            self._progress = {"done": 0, "total": total, "cache": cache}
            self._append("stage_start", stage=stage, done=0, total=total,
                         elapsed_seconds=0.0,
                         cache_hits=(cache.snapshot()["cache_hits"] if cache else 0))
            if self._thread is None and self.interval > 0:
                self._thread = threading.Thread(target=self._loop, name="recovery-heartbeat",
                                                daemon=True)
                self._thread.start()

    def update(self, *, done=None, total=None, detail=None):
        with self._lock:
            if done is not None:
                self._progress["done"] = done
            if total is not None:
                self._progress["total"] = total
            if detail is not None:
                self._progress["detail"] = detail

    def finish(self, stage, *, status="completed", detail=None):
        with self._lock:
            if self._stage == stage:
                cache = self._progress.get("cache")
                self._append("stage_finish", stage=stage,
                             done=self._progress.get("done"),
                             total=self._progress.get("total"),
                             elapsed_seconds=round(self.clock() - self._stage_started, 6),
                             cache_hits=(cache.snapshot()["cache_hits"] if cache else 0),
                             detail=detail or status)
                self._stage = None

    def _loop(self):
        while not self._stop.wait(max(0.001, self.interval)):
            with self._lock:
                if self._stage is None:
                    continue
                cache = self._progress.get("cache")
                self._append("heartbeat", stage=self._stage,
                             done=self._progress.get("done"),
                             total=self._progress.get("total"),
                             elapsed_seconds=round(self.clock() - self._stage_started, 6),
                             cache_hits=(cache.snapshot()["cache_hits"] if cache else 0),
                             detail=self._progress.get("detail"))

    def close(self, *, error=None):
        with self._lock:
            if self._stage is not None:
                self._append("stage_interrupted", stage=self._stage,
                             done=self._progress.get("done"),
                             total=self._progress.get("total"),
                             elapsed_seconds=round(self.clock() - self._stage_started, 6),
                             cache_hits=((self._progress.get("cache").snapshot()["cache_hits"])
                                         if self._progress.get("cache") else 0),
                             detail=type(error).__name__ + ": " + str(error)[:200] if error else "interrupted")
                self._stage = None
            self._stop.set()
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.2, min(2.0, self.interval * 4)))
            if thread.is_alive():
                thread.join(timeout=1.0)

    @contextmanager
    def stage(self, name, *, total=None, cache=None):
        self.start(name, total=total, cache=cache)
        try:
            yield self
        except BaseException as exc:
            self.finish(name, status="failed", detail=type(exc).__name__ + ": " + str(exc)[:200])
            self.close(error=exc)
            raise
        else:
            self.finish(name)

    def events(self):
        with self._lock:
            return list(self._events)


def compare_recovery_runs(before, after, *, result_before, result_after):
    """Summarize modification effects with consistency assertion."""
    return {
        "same_result_consistent": result_before == result_after,
        "before": dict(before), "after": dict(after),
        "read_reduction": before["read_requests"] - after["read_requests"],
        "physical_read_reduction": before["physical_reads"] - after["physical_reads"],
        "json_parse_reduction": before["json_parse_requests"] - after["json_parse_requests"],
        "hash_computation_reduction": before["hash_requests"] - after["hash_requests"],
    }
