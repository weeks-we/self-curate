"""Fixed-size, deterministic sub-pool preparation for the next ordinary experiment.

This is deliberately separate from the legacy ``prepare`` path: it supports
streaming Parquet/JSONL, the three new native schemas, stable question/content
identity, deterministic dedup/sampling, optional three-tokenizer admission and
resumable publication.  It never downloads data and never calls a teacher.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import re
import sqlite3
import glob
from collections import Counter, defaultdict
from pathlib import Path

from self_curate.experiments.ordinary.common import digest, rows, sha, write

OFFICIAL = {
    "coding": {"repo": "nvidia/OpenCodeInstruct", "revision": "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d",
               "url": "https://huggingface.co/datasets/nvidia/OpenCodeInstruct"},
    "math": {"repo": "nvidia/OpenMathInstruct-2", "revision": "469216e3f46f4dacf476b382e192485ea51a143e",
             "url": "https://huggingface.co/datasets/nvidia/OpenMathInstruct-2"},
    "if": {"repo": "kkk-an/UltraIF-sft-175k", "revision": "1c14ef537756de2a41ee75a61c34711719f18d74",
           "url": "https://huggingface.co/datasets/kkk-an/UltraIF-sft-175k"},
}


def source_lock(path=None):
    value = {"schema": "ordinary-next-source-lock-v1", "approved": False,
             "sources": OFFICIAL, "note": "revisions captured from local metadata; verify before download"}
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write(path, value)
    return value


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def _one_solution(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        values = [v.strip() for v in value if isinstance(v, str) and v.strip()]
    else:
        return ""
    return min(values, key=lambda v: digest(v)) if values else ""


def _history(value):
    if value is None:
        return []
    if isinstance(value, str):
        parsed = json.loads(value)
        value = parsed
    if not isinstance(value, list):
        raise ValueError("history_not_list")
    result = []
    for item in value:
        if isinstance(item, dict) and 'from' in item:
            role={'human':'user','gpt':'assistant','system':'system'}.get(item['from'])
            item={**item,'role':role,'content':item.get('value')}
        if not isinstance(item, dict) or item.get("role") not in ("system", "user", "assistant"):
            raise ValueError("history_role_invalid")
        if item.get("images") or item.get("image") or item.get("tool_calls"):
            raise ValueError("multimodal_or_tool_history")
        content = item.get("content")
        if not isinstance(content, str):
            raise ValueError("history_content_not_text")
        result.append({"role": item["role"], "content": content})
    roles=[m['role'] for m in result]
    dialogue=roles[1:] if roles and roles[0]=='system' else roles
    if any(r!=('user' if i%2==0 else 'assistant') for i,r in enumerate(dialogue)) or len(dialogue)%2:
        raise ValueError('history_must_be_complete_alternating_pairs')
    return result


def _families(domain, row, source_id, qhash=None):
    value = row.get("family_ids") or row.get("source_family") or row.get("family")
    values = value if isinstance(value, (list, tuple)) else [value]
    result = []
    for item in values:
        if isinstance(item, dict):
            item = item.get("source_id") or item.get("repo")
        if item not in (None, ""):
            result.append(f"{domain}:{item}")
    if not result:
        # No explicit family: each question is its own family; never make all
        # generic rows one giant family.
        result = [f"{domain}:unknown:{qhash or source_id or 'unidentified'}"]
    return sorted(set(result))


def adapt(domain, row, source):
    if not isinstance(row, dict):
        raise ValueError("row_not_object")
    for key in ("image", "images", "picture_num", "tool_calls", "tools"):
        if row.get(key) not in (None, "", "0", 0, [], {}):
            if key == "picture_num" and str(row.get(key)).strip() in ("0", "0.0", "None"):
                continue
            raise ValueError("unsupported_" + key)
    source_id = row.get("id") or row.get("question_id") or row.get("problem_id")
    if domain == "coding":
        prompt = _text(row.get("input") or row.get("question") or row.get("prompt"))
        answer = _text(row.get("output") or row.get("solution"))
        if not answer:
            answer = _one_solution(row.get("solutions"))
        stratum = _text(row.get("domain") or row.get("generation_algorithm") or "unknown")
        if not prompt or not answer:
            raise ValueError("empty_supervision")
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        context = prompt
        metadata = {"native_domain": row.get("domain"), "generation_algorithm": row.get("generation_algorithm"),
                    "source_url": row.get("url"), "difficulty": row.get("difficulty")}
        for field in ('llm_judgement','unit_tests','tests_execution_status','average_test_score'):
            if field in row:metadata[field]=row[field]
    elif domain == "math":
        prompt = _text(row.get("problem") or row.get("question") or row.get("input"))
        answer = _text(row.get("generated_solution") or row.get("solution"))
        if not answer:
            answer = _one_solution(row.get("solutions"))
        if not prompt or not answer:
            raise ValueError("empty_supervision")
        stratum = _text(row.get("problem_source") or row.get("source") or "unknown")
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        context = prompt
        metadata = {"problem_type": row.get("problem_type"), "answer": row.get("expected_answer",row.get("answer")),
                    "problem_source": row.get('problem_source'),
                    "source": row.get("source"), "reference_provenance": row.get("reference_provenance")}
    elif domain == "if":
        history = _history(row.get("history"))
        instruction = _text(row.get("instruction") or row.get("prompt"))
        output = _text(row.get("output") or row.get("response"))
        if not history and isinstance(row.get("messages"), list):
            history = _history(row["messages"])
            if history and history[-1]["role"] == "assistant":
                output = output or history.pop()["content"]
            if history and history[-1]["role"] == "user":
                instruction = instruction or history.pop()["content"]
        if not instruction or not output:
            raise ValueError("empty_supervision")
        messages = history + [{"role": "user", "content": instruction},
                              {"role": "assistant", "content": output}]
        # Only the final assistant answer is supervised later; history is retained.
        context = "\n".join(m["content"] for m in messages if m["role"] in ("system", "user"))
        turns = sum(1 for m in messages if m["role"] == "user")
        stratum = ("multi" if turns > 1 else "single") + f":{turns}"
        metadata = {"history_turns": turns, "source_id": row.get("id"), "style": row.get("style")}
    else:
        raise ValueError("unknown_domain")
    if domain == "if":
        context = json.dumps(messages[:-1], ensure_ascii=False, sort_keys=True)
    normalized = re.sub(r"\s+", " ", context).strip().casefold()
    qhash = digest(normalized)
    content_hash = digest(messages)
    family_ids = _families(domain, row, source_id, qhash)
    isolation_hashes=[qhash]
    if domain=='if':
        users=[m['content'] for m in messages[:-1] if m['role']=='user']
        family_ids.append('if:root:'+digest(re.sub(r'\s+',' ',users[0]).strip().casefold()))
        if len(users)==1:
            isolation_hashes.append(digest(re.sub(r'\s+',' ',users[0]).strip().casefold()))
    return {
        "schema": "ordinary-next-example-v1",
        "id": f"{domain}-{qhash}",
        "domain": domain,
        "question_hash": qhash,
        "content_hash": content_hash,
        "source": {"repo": source["repo"], "revision": source["revision"],
                   "split": source.get("split", "train"), "source_id": source_id},
        "source_family": family_ids[0],
        "family_ids": family_ids,
        "isolation_hashes": sorted(set(isolation_hashes)),
        "stratum": stratum,
        "messages": messages,
        "raw_labels": row.get("skill_types") or row.get("constraints") or row.get("problem_type"),
        "label_status": "pending",
        "metadata": metadata,
    }


def attach_labels(row, skills, *, tokenizer=None, label_version="ordinary-next-label-v1",
                  provenance=None):
    """Bind real labels to a frozen pending row before any M1/training consumer.

    A pending row is never silently promoted: labels must be nonempty, the
    target must be the final assistant message, and the answer token count is
    recomputed with the supplied admission tokenizer.
    """
    if row.get("schema") != "ordinary-next-example-v1":
        raise ValueError("Only ordinary-next-example-v1 rows can be labeled")
    labels = sorted({str(value).strip() for value in (skills or ()) if str(value).strip()})
    if not labels:
        raise ValueError("Labeled sample needs at least one nonempty skill")
    messages = row.get("messages") or []
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Labeled sample needs a final assistant target")
    if tokenizer is None:
        tokens = row.get("answer_tokens")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise ValueError("No tokenizer supplied and answer_tokens is not a positive integer")
    else:
        tokens = int(tokenizer.answer_tokens(messages[-1]["content"]))
    if tokens < 1:
        raise ValueError("Answer token count must be positive")
    return {
        **row,
        "skills": labels,
        "raw_labels": list(row.get("raw_labels") or ()),
        "label_status": "labeled",
        "label_version": label_version,
        "answer_tokens": tokens,
        "label_provenance": dict(provenance or {}),
        "label_binding": {
            "messages_sha256": digest(messages),
            "attached_skills": labels,
            "label_version": label_version,
        },
    }


def iter_rows(path, *, batch_size=4096):
    path = Path(path)
    if path.suffix in (".jsonl", ".gz"):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
        return
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise RuntimeError("parquet input requires pyarrow") from exc
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            yield row


class AdmissionTokenizer:
    def __init__(self, name, tokenizer):
        self.name = name
        self.tokenizer = tokenizer
        self.kind = "real"
        self.identity = digest({
            "name": name, "tokenizer_id": str(getattr(tokenizer, "name_or_path", name)),
            "revision": str(getattr(tokenizer, "init_kwargs", {}).get("revision", "unknown")),
            "backend_tokenizer": self._identity(),
            "chat_template": getattr(tokenizer, "chat_template", None),
            "eos_token": getattr(tokenizer, "eos_token", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "pad_token": getattr(tokenizer, "pad_token", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            "enable_thinking": False, "special_tokens": dict(getattr(tokenizer, "special_tokens_map", {}) or {}),
            "admission_alignment": "ordinary-final-assistant-native-eos-v1",
        })

    def _identity(self):
        try:
            return self.tokenizer.backend_tokenizer.to_str()
        except Exception:
            return str(self.tokenizer)

    def count(self, messages):
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError("admission_needs_target_assistant")
        try:
            value = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False,
                enable_thinking=False)
        except TypeError:
            value = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False)
        if hasattr(value, "keys"):
            value = value["input_ids"]
        if len(value)<=8192:
            # Admission must prove that the same native template can actually
            # build training labels, not just that its rendered length fits.
            from self_curate.training.ordinary import encode_example
            encoded=encode_example({'messages':messages},self.tokenizer,8192,last_assistant_only=True)
            if encoded['input_ids']!=list(value):
                raise ValueError('admission_training_tokenization_mismatch')
        return len(value)

    def answer_tokens(self, answer):
        return len(self.tokenizer.encode(answer, add_special_tokens=False))


class CharAdmissionTokenizer:
    """Explicit local test fallback; never accepted by formal CLI."""

    kind = "char"
    def __init__(self, name="char"):
        self.name = name
        self.identity = digest({"name": name, "kind": "char"})

    def count(self, messages):
        return max(1, sum(len(m.get("content", "")) for m in messages) // 4)

    def answer_tokens(self, answer):
        return max(1, len(answer) // 4)


def _benchmark_hashes(paths, domain):
    qhashes, families = set(), set()
    for path in paths or ():
        for row in iter_rows(path):
            qhash = None
            for key in ("question", "problem", "prompt", "input", "instruction"):
                value = row.get(key)
                if isinstance(value, str) and value.strip():
                    qhash = digest(re.sub(r"\s+", " ", value).strip().casefold())
                    qhashes.add(qhash)
                    break
            families.update(_families(domain, row, row.get("id"), qhash))
            if row.get('question_hash'):qhashes.add(row['question_hash'])
            if domain=='if' and qhash:
                families.add('if:root:'+qhash)
    return qhashes, families


def _largest_remainder(counts, target):
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("no eligible rows")
    exact = {k: target * v / total for k, v in counts.items()}
    result = {k: int(v) for k, v in exact.items()}
    left = target - sum(result.values())
    for key in sorted(exact, key=lambda k: (-(exact[k] - result[k]), k))[:left]:
        result[key] += 1
    return result


def prepare(*, domain, input_paths, output, source, target_count=100000,
            dev_per_group=50, seed=42, tokenizers, benchmark_paths=(),
            allow_shortfall=False, resume=False, batch_size=4096, char_test=False,
            allow_single_tokenizer=False):
    source = dict(source)
    if type(target_count) is not int or target_count<1 or type(dev_per_group) is not int or dev_per_group<0:
        raise ValueError('Positive integer target and nonnegative development count required')
    if source.get("revision") in (None, "", "main"):
        raise ValueError("source revision must be pinned, not main")
    single_if = allow_single_tokenizer and domain == "if" and len(tokenizers) == 1
    if not char_test and len(tokenizers) != 3 and not single_if:
        raise ValueError("formal admission requires exactly three real tokenizers")
    if char_test and not tokenizers:
        raise ValueError("provide at least one admission tokenizer")
    identities = {t.identity for t in tokenizers}
    if len(identities) != len(tokenizers) or len({t.name for t in tokenizers})!=len(tokenizers):
        raise ValueError("admission tokenizers must have distinct identities")
    output = Path(output)
    input_hashes = {str(Path(path)): sha(path) for path in sorted(input_paths, key=str)}
    benchmark_paths = tuple(benchmark_paths)
    benchmark_sha = {str(Path(path)): sha(path) for path in sorted(benchmark_paths, key=str)}
    benchmark_q, benchmark_f = _benchmark_hashes(benchmark_paths, domain)
    isolation = {"questions_sha256": digest(sorted(benchmark_q)),
                 "families_sha256": digest(sorted(benchmark_f)),
                 "question_count": len(benchmark_q), "family_count": len(benchmark_f)}
    request = {
        "domain": domain, "source_revision": source.get("revision"), "seed": seed,
        "target_count": target_count, "dev_per_group": dev_per_group,
        "inputs": input_hashes, "benchmarks": benchmark_sha,
        "isolation": isolation,
        "tokenizers": {t.name: t.identity for t in tokenizers},
        "algorithm": "native-schema-v4>dedup>family-components>isolation>dev>common-length-and-eos>stratified-hash",
        "shortfall_policy": "allow" if allow_shortfall else "fail",
        "test_mode": bool(char_test),
    }
    staging = output.with_name(output.name + ".staging")
    if output.exists():
        if not resume:
            raise FileExistsError("Prepared pool is immutable; use --resume")
        return _load_complete(output, source, domain, target_count, tokenizers,
                              seed=seed, dev_per_group=dev_per_group, request=request)
    if staging.exists() and not resume:
        raise FileExistsError("Incomplete staging exists; use --resume")
    staging.mkdir(parents=True, exist_ok=True)
    request_path = staging / "request.json"
    if request_path.exists():
        if json.loads(request_path.read_text(encoding="utf-8")) != request:
            raise ValueError("Resume request identity differs; refusing to mix staging")
    else:
        write(request_path, request)
    db_path = staging / "staging.sqlite3"
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS rows(
        qhash TEXT PRIMARY KEY, id TEXT, content_hash TEXT, group_name TEXT,
        rank TEXT, family TEXT, record TEXT, split TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS rows_group ON rows(group_name, rank)")
    db.commit()
    excluded = Counter(); scanned = 0
    for path in input_paths:
        for row in iter_rows(path, batch_size=batch_size):
            scanned += 1
            try:
                record = adapt(domain, row, source)
                if (set(record['isolation_hashes']) & benchmark_q
                        or set(record["family_ids"]) & benchmark_f):
                    benchmark_f.update(record['family_ids'])
                    raise ValueError("benchmark_isolation")
                existing = db.execute("SELECT content_hash FROM rows WHERE qhash=?",
                                      (record["question_hash"],)).fetchone()
                if existing is not None and existing[0] <= record["content_hash"]:
                    excluded["duplicate_question_kept_stable_answer"] += 1
                    continue
                rank = digest({"seed": seed, "qhash": record["question_hash"]})
                db.execute("""INSERT INTO rows(qhash,id,content_hash,group_name,rank,family,record,split)
                    VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(qhash) DO UPDATE SET
                    id=excluded.id,content_hash=excluded.content_hash,
                    group_name=excluded.group_name,rank=excluded.rank,
                    family=excluded.family,record=excluded.record,split='train'""",
                    (record["question_hash"], record["id"], record["content_hash"],
                     record["stratum"], rank, json.dumps(record["family_ids"]),
                     json.dumps(record, ensure_ascii=False), "train"))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                excluded[str(exc)] += 1
        db.commit()
    changed=True
    while changed and benchmark_f:
        changed=False
        for family, in db.execute('SELECT family FROM rows'):
            values=set(json.loads(family))
            if values & benchmark_f and not values<=benchmark_f:
                benchmark_f.update(values);changed=True
    for qhash,family in db.execute('SELECT qhash,family FROM rows'):
        if set(json.loads(family)) & benchmark_f:
            db.execute('DELETE FROM rows WHERE qhash=?',(qhash,))
            excluded['benchmark_family_isolation']+=1
    db.commit()
    # Deterministic development holdout per stratum before training quota.
    groups = [row[0] for row in db.execute("SELECT DISTINCT group_name FROM rows ORDER BY group_name")]
    dev_families = set()
    for group in groups:
        ids = [row[0] for row in db.execute(
            "SELECT qhash FROM rows WHERE group_name=? ORDER BY rank, qhash LIMIT ?",
            (group, int(dev_per_group)))]
        for qhash in ids:
            payload = db.execute("SELECT family FROM rows WHERE qhash=?", (qhash,)).fetchone()
            if payload:
                dev_families.update(json.loads(payload[0]))
    # Expand the entire connected component, including A--(A,B)--B chains.
    changed=True
    while changed and dev_families:
        changed=False
        for family, in db.execute('SELECT family FROM rows'):
            values=set(json.loads(family))
            if values & dev_families and not values<=dev_families:
                dev_families.update(values);changed=True
    if dev_families:
        for qhash, family in db.execute("SELECT qhash, family FROM rows"):
            if set(json.loads(family)) & dev_families:
                db.execute("UPDATE rows SET split='dev' WHERE qhash=?", (qhash,))
    db.commit()
    counts = {row[0]: row[1] for row in db.execute(
        "SELECT group_name, COUNT(*) FROM rows WHERE split='train' GROUP BY group_name")}
    quotas = _largest_remainder(counts, target_count)
    accepted = []
    shortfall = {}
    for group in sorted(quotas):
        need = quotas[group]
        taken = 0
        if need <= 0:
            continue
        for qhash, payload in db.execute(
                "SELECT qhash, record FROM rows WHERE group_name=? AND split='train' "
                "ORDER BY rank, qhash", (group,)):
            record = json.loads(payload)
            try:
                lengths = {t.name: t.count(record["messages"]) for t in tokenizers}
                if any(value > 8192 for value in lengths.values()):
                    raise ValueError("over_length_common_8192")
                record["lengths"] = lengths
                record["length_tokenizers"] = {t.name: t.identity for t in tokenizers}
                record["admission"] = {t.name: "accepted" for t in tokenizers}
                record["answer_tokens"] = {t.name: t.answer_tokens(record["messages"][-1]["content"])
                                           for t in tokenizers}
                record["supervision_policy"] = "last_assistant_only_v1"
                accepted.append(record)
                taken += 1
                if taken >= need:
                    break
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                excluded[str(exc)] += 1
        if taken < need:
            shortfall[group] = need - taken
    if shortfall and not allow_shortfall:
        raise ValueError("source shortfall: " + json.dumps(shortfall, sort_keys=True))
    # Stable output order: group, rank via the record's question hash.
    accepted.sort(key=lambda r: (r["stratum"], digest({"seed": seed, "qhash": r["question_hash"]})))
    pool = staging / "pool.jsonl"
    with pool.open("w", encoding="utf-8") as stream:
        for record in accepted:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    dev = staging / "dev.jsonl"
    dev_count = 0; dev_rejected = Counter()
    with dev.open("w", encoding="utf-8") as stream:
        for qhash, payload in db.execute(
                "SELECT qhash, record FROM rows WHERE split='dev' ORDER BY group_name, rank, qhash"):
            record = json.loads(payload)
            try:
                lengths = {t.name: t.count(record["messages"]) for t in tokenizers}
                if any(value > 8192 for value in lengths.values()):
                    raise ValueError("dev_over_length_common_8192")
                record["lengths"] = lengths
                record["admission"] = {t.name: "accepted" for t in tokenizers}
            except (ValueError, KeyError, TypeError) as exc:
                dev_rejected[str(exc)] += 1
                continue
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            dev_count += 1
    with (staging / "excluded.jsonl").open("w", encoding="utf-8") as stream:
        for reason, count in sorted(excluded.items()):
            stream.write(json.dumps({"reason": reason, "count": count}) + "\n")
    db.execute("UPDATE rows SET split='excluded' WHERE split='train'")
    db.commit()
    try:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.DatabaseError:
        pass
    db.close()
    manifest = {
        "schema": "ordinary-next-pool-v1", "domain": domain, "source": source,
        "source_revision": source["revision"], "seed": seed, "target_count": target_count,
        "scanned": scanned, "accepted": len(accepted), "dev_count": dev_count,
        "dev_per_group": dev_per_group,
        "isolation": isolation,
        "dev_rejected": dict(dev_rejected),
        "group_quotas": quotas, "shortfall": shortfall, "excluded": dict(excluded),
        "tokenizers": {t.name: {"identity": t.identity, "kind": t.kind} for t in tokenizers},
        "order": "group_name, digest(seed,question_hash); stable across shard order",
        "supervision_policy": "last_assistant_only_v1",
        "dev_status": "held_out_pending_formal_approval",
        "label_status": "pending",
        "approved": False,
        "synthetic": bool(char_test),
        "files": {"pool.jsonl": sha(pool), "dev.jsonl": sha(dev),
                  "excluded.jsonl": sha(staging / "excluded.jsonl")},
        "inputs": input_hashes, "request_identity": digest(request),
    }
    write(staging / "manifest.json", manifest)
    write(staging / "source-lock.json", source_lock())
    write(staging / "checksums.json", {name: sha(staging / name) for name in
          ("pool.jsonl", "dev.jsonl", "excluded.jsonl", "manifest.json", "source-lock.json", "request.json")})
    file_checksums = {name: sha(staging / name) for name in
                      ("pool.jsonl", "dev.jsonl", "excluded.jsonl", "manifest.json",
                       "source-lock.json", "request.json")}
    write(staging / "complete.json", {"schema": "ordinary-next-pool-complete-v1",
          "manifest_sha256": sha(staging / "manifest.json"),
          "files": file_checksums,
          "identity": digest({k: manifest[k] for k in ("domain", "source_revision", "seed",
                                                       "target_count", "files")})})
    _publish_staging(staging, output)
    return manifest


def _publish_staging(staging, output):
    """Publish only after the SQLite/WAL handles are released on Windows."""
    import gc
    import os
    import shutil
    import time
    gc.collect()
    for path in staging.glob("staging.sqlite3*"):
        try:
            path.unlink()
        except OSError:
            pass
    for _ in range(10):
        try:
            os.replace(staging, output)
            return
        except PermissionError:
            time.sleep(0.1)
    temporary = output.with_name(output.name + ".publish")
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(staging, temporary)
    os.replace(temporary, output)
    shutil.rmtree(staging, ignore_errors=True)


def _load_complete(output, source, domain, target_count, tokenizers, *, seed, dev_per_group, request):
    complete = json.loads((output / "complete.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if complete.get("manifest_sha256") != sha(output / "manifest.json"):
        raise ValueError("Published manifest checksum changed")
    if (manifest.get("domain"), manifest.get("source_revision"),
            manifest.get("target_count"), manifest.get("seed"),
            manifest.get("dev_per_group"), manifest.get("request_identity")) != (
            domain, source.get("revision"), target_count, seed, dev_per_group,
            digest(request)):
        raise ValueError("Published pool identity differs from resume request")
    if manifest.get("isolation") != request.get("isolation"):
        raise ValueError("Published isolation manifest differs from resume request")
    expected = {t.name: t.identity for t in tokenizers}
    actual = {name: row["identity"] for name, row in manifest["tokenizers"].items()}
    if expected != actual:
        raise ValueError("Published tokenizer identities differ from resume request")
    for name, checksum in (complete.get("files") or {}).items():
        path = output / name
        if not path.is_file() or sha(path) != checksum:
            raise ValueError("Published pool file changed: " + name)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m self_curate.preparation.subpool")
    sub = p.add_subparsers(dest="command", required=True)
    lock = sub.add_parser("source-lock")
    lock.add_argument("--output", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--domain", choices=("coding", "math", "if"), required=True)
    q.add_argument("--input", action="append", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--target", type=int, default=100000)
    q.add_argument("--dev-per-group", type=int, default=50)
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--tokenizer", action="append", default=[])
    q.add_argument("--benchmark", action="append", default=[])
    q.add_argument('--benchmark-manifest',action='append',default=[],help='ordinary-benchmarks-v1 manifest; enumerates and verifies only task files')
    q.add_argument("--allow-shortfall", action="store_true")
    q.add_argument("--resume", action="store_true")
    q.add_argument("--char-test", action="store_true",
                   help="explicit test-only character admission; never formal")
    q.add_argument("--allow-single-tokenizer", action="store_true",
                   help="old IF single-model engineering admission; one real tokenizer only")
    q.add_argument("--source-repo")
    q.add_argument("--source-revision")
    q.add_argument("--source-url")
    args = p.parse_args(argv)
    if args.command == "source-lock":
        source_lock(args.output)
        print(args.output)
        return 0
    if args.source_repo:
        if not args.source_revision:
            raise ValueError("--source-repo requires --source-revision")
        source = {"repo": args.source_repo, "revision": args.source_revision,
                  "url": args.source_url or "", "split": "train"}
    else:
        source = OFFICIAL[args.domain]
    expanded=[]
    for pattern in args.input:
        matches=glob.glob(pattern)
        if not matches:raise FileNotFoundError('No input matches: '+pattern)
        expanded.extend(matches)
    args.input=sorted(set(expanded))
    for name in args.benchmark_manifest:
        manifest=json.loads(Path(name).read_text(encoding='utf-8'))
        if manifest.get('schema')!='ordinary-benchmarks-v1':
            raise ValueError('Unsupported benchmark manifest schema')
        for asset in manifest['benchmarks'].values():
            path=Path(asset['path'])
            if not path.is_absolute():path=Path(name).resolve().parent/path
            if sha(path)!=asset['sha256']:raise ValueError('Benchmark task checksum changed')
            args.benchmark.append(str(path))
    args.benchmark=sorted(set(args.benchmark))
    tokenizers = []
    if args.char_test:
        tokenizers = [CharAdmissionTokenizer("tiny")]
    else:
        from transformers import AutoTokenizer
        for path in args.tokenizer:
            tokenizers.append(AdmissionTokenizer(path, AutoTokenizer.from_pretrained(path, local_files_only=True)))
    result = prepare(domain=args.domain, input_paths=args.input, output=args.output,
                     source=source, target_count=args.target, dev_per_group=args.dev_per_group,
                     seed=args.seed, tokenizers=tokenizers, benchmark_paths=args.benchmark,
                     allow_shortfall=args.allow_shortfall, resume=args.resume,
                     char_test=args.char_test,
                     allow_single_tokenizer=args.allow_single_tokenizer)
    print(json.dumps({"accepted": result["accepted"], "dev": result["dev_count"],
                      "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
