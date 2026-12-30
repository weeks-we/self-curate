"""One-shot lab checks. No formal training or benchmark execution."""
import importlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import errno
import traceback


def require(ok, message):
    if not ok:
        raise ValueError(message)


def wait_port(port, timeout=15):
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.socket() as sock:
                if sys.platform.startswith("linux"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
                sock.listen(1)
            return
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                raise RuntimeError(f"127.0.0.1:{port} unavailable: {exc}") from exc
            time.sleep(0.5)


def collect_errors(out):
    target = out / "diagnostics.txt"
    with target.open("w", encoding="utf8") as report:
        for path in sorted(out.rglob("*.log")):
            lines = path.read_text(encoding="utf8", errors="replace").splitlines()
            indices = set(range(max(0, len(lines)-12), len(lines)))
            errors = [i for i, line in enumerate(lines) if re.search(
                r"Traceback|\w+Error:|Exception:|FATAL|out of memory|CUDA error|failed to", line, re.I)]
            for i in errors[:8] + errors[-8:]:
                indices.update(range(max(0, i-5), min(len(lines), i+8)))
            print("====", path.relative_to(out), "====", file=report)
            for i in sorted(indices):
                print(i+1, lines[i][:1500], file=report)
    print("Diagnostics:", target)


def main():
    role_only = sys.argv[1:] == ["--role-only"]
    services_only = role_only or sys.argv[1:] == ["--services-only"]
    services = ("role-service",) if role_only else ("role-service", "compute-dev", "two-card-handoff")
    if len(sys.argv) > 1 and not services_only:
        require(len(sys.argv) == 3 and sys.argv[1] == "--logs-only", "Usage: --logs-only AUDIT_DIR")
        audit = Path(sys.argv[2]).resolve()
        require((audit / "summary.json").is_file(), "Missing audit summary")
        collect_errors(audit)
        return 0
    repo = Path(__file__).resolve().parents[2]
    os.chdir(repo)
    env = os.environ
    # Avoid FlashInfer sampling JIT on lab nvcc without --compress-mode.
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    print("VLLM_USE_FLASHINFER_SAMPLER=" + env["VLLM_USE_FLASHINFER_SAMPLER"], flush=True)
    env.update(CUDA_VISIBLE_DEVICES="", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               HF_HUB_OFFLINE="1", PYTHONPATH=str(repo / "src") + os.pathsep + env.get("PYTHONPATH", ""))
    sys.path.insert(0, str(repo / "src"))
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = "127.0.0.1,localhost,::1," + env.get(key, "")
    root = (repo / "lab24").resolve()
    work = root / "dual4090"
    work.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="audit-", dir=work))
    print("Logs:", out, flush=True)
    pkg = "self_curate.experiments.ordinary."
    config = repo / "configs/ordinary/exp003_framework_lora_dual4090.json"
    initial = root / "initial/qwen3_4b"
    batch = out / "job"
    bundle = batch / "bundle/bundle.json"
    env.update(DUAL4090_CONFIG=str(config), DUAL4090_SMOKE_ROOT=str(work),
               BUNDLE_DIR=str(batch), BUNDLE=str(bundle), PROBE_DIR=str(out / "probes"),
               MODEL="qwen3_4b", MODEL_PATH=str(root / "assets/models/qwen3_4b"),
               TOKENIZER=str(root / "assets/models/qwen3_4b"), POOL=str(root / "if-pool.jsonl"),
               LENGTHS=str(root / "lengths-qwen3_4b.json"), INITIAL_ADAPTER=str(initial / "adapter"),
               BENCHMARK_IDS=str(work / "benchmark-excluded-ids.txt"))
    env.setdefault("BINDINGS", str(root / "bindings-qwen3_4b.json"))
    env.setdefault("SCORING_ASSETS", str(root / "scoring/lora-qwen3_4b/asset.json"))
    env.setdefault("FRAMEWORK_IF_CHECKER_MODULE", pkg + "if_dev180")
    results = {}

    def step(name, fn, depends=()):
        failed = [k for k in depends if results[k] != "PASS"]
        if failed:
            results[name] = "BLOCKED " + ", ".join(failed)
        else:
            print("Checking", name, flush=True)
            try:
                fn()
                results[name] = "PASS"
            except Exception as exc:
                results[name] = "FAIL " + str(exc)[:300]
                (out / (name + ".error")).write_text(traceback.format_exc(), encoding="utf8")
        print(name, results[name], flush=True)
        (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf8")

    def run(name, *args):
        with (out / (name + ".log")).open("wb") as log:
            ret = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
        if ret.returncode:
            with (out / (name + ".log")).open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 1200))
                print(log.read().decode("utf8", errors="replace"), flush=True)
            raise RuntimeError(f"exit {ret.returncode}, see {name}.log")

    def bootstrap():
        meta = json.loads((initial / "initial-model.json").read_text(encoding="utf8"))
        require((initial / "adapter").is_dir(), "Missing A0")
        env["INITIAL_ADAPTER_HASH"] = meta["adapter_hash"]
        run("bootstrap", sys.executable, "-m", pkg + "dual_bootstrap", "--root", root, "--config", config)

    def gpu(key):
        from self_curate.experiments.ordinary.framework_dual4090 import device_snapshot
        uid = env.get(key, "")
        require(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uid), "Set " + key)
        dev = device_snapshot(uid)
        print(uid, dev["device_name"], dev["memory_free_bytes"] // 2**20, "MiB free")
        require("4090" in str(dev["device_name"]) and not dev["processes"]
                and dev["memory_free_bytes"] >= 20 * 2**30, "Wrong GPU, busy or insufficient VRAM")

    def port(key, expected):
        require(int(env.get(key, expected)) == expected, "Unexpected port for " + key)
        wait_port(expected)

    def interface(key, attr):
        name = env.get(key, "")
        require(name, "Set " + key)
        if not attr:
            name, attr = name.rsplit(":", 1)
        require(callable(getattr(importlib.import_module(name), attr)), "Missing callable " + attr)

    def asset(key):
        path = Path(env[key])
        require(path.is_file(), "Missing " + str(path))
        data = json.loads(path.read_text(encoding="utf8"))
        require(isinstance(data, dict) and data, "Empty or invalid " + key)

    step("pip", lambda: run("pip", sys.executable, "-m", "pip", "check"))
    step("bootstrap", bootstrap)
    step("dev180", lambda: run("dev180", sys.executable, "-m", pkg + "if_dev180", root))
    for key in ("BINDINGS", "SCORING_ASSETS"):
        step(key + "_json", lambda: asset(key))
    for key, attr in (("ROLE_IDENTITY_CHECK", None), ("FRAMEWORK_IF_CHECKER_MODULE", "check"),
                      ("FRAMEWORK_NICE_MODULE", "build_nice_evaluator")):
        step(key, lambda: interface(key, attr))
    for key in ("ROLE_GPU_UUID", "COMPUTE_GPU_UUID"):
        step(key, lambda: gpu(key))
    step("distinct", lambda: require(env.get("ROLE_GPU_UUID") != env.get("COMPUTE_GPU_UUID"), "Repeated GPU"))
    step("role_port", lambda: port("ROLE_PORT", 8101))
    step("compute_port", lambda: port("COMPUTE_PORT", 8102))
    hardware_checks = ["pip", "bootstrap", "dev180", "ROLE_GPU_UUID", "COMPUTE_GPU_UUID",
                       "distinct"]

    def hardware_only():
        from self_curate.experiments.ordinary.common import read, rows, write, sha
        from self_curate.experiments.ordinary.framework_skill_protocol import freeze_training_pool
        from self_curate.experiments.ordinary.framework_lab24 import validate_bf16_model
        from framework_lora_dual4090_probe import _load_bundle
        cfg = read(config)
        cfg["hardware"] = dict(cfg.get("hardware") or {}, role_gpu_uuid=env["ROLE_GPU_UUID"],
                               compute_gpu_uuid=env["COMPUTE_GPU_UUID"])
        split = read(work / "if-split-preview.json")
        data = list(rows(env["POOL"]))
        dev = set(split["dev"]["unique_ids"])
        excluded = set(Path(env["BENCHMARK_IDS"]).read_text().splitlines())
        frozen = freeze_training_pool(data, max_length=2048, length_by_id=read(env["LENGTHS"])["lengths"],
                                      excluded_ids=dev, benchmark_ids=excluded)
        train = set(frozen["admitted_ids"])
        require(train and not train.intersection(dev | excluded), "Pool overlap")
        probe = out / "hardware"
        probe.mkdir()
        dev_path = probe / "dev.jsonl"
        train_path = probe / "pool.jsonl"
        with dev_path.open("w", encoding="utf8") as d, train_path.open("w", encoding="utf8") as t:
            for row in data:
                if row["id"] in dev:
                    d.write(json.dumps({"id": row["id"], "messages": row["messages"][:-1]}) + "\n")
                elif row["id"] in train and t.tell() == 0:
                    t.write(json.dumps(row) + "\n")
        require(train_path.stat().st_size > 0, "No eligible training example")
        path = probe / "hardware-input.json"
        write(path, {"hardware_only": True, "approved": False, "config": cfg,
                     "model_id": "qwen3_4b", "revision": cfg["model"]["revision"],
                     "model_path": env["MODEL_PATH"], "tokenizer": env["TOKENIZER"],
                     "role_model_id": "lora-role", "initial_adapter": env["INITIAL_ADAPTER"],
                     "pool": str(probe), "if_dev_rows": str(dev_path)})
        _, _, serving, _, role, compute = _load_bundle(path)
        require((role, compute) == (env["ROLE_GPU_UUID"], env["COMPUTE_GPU_UUID"])
                and (serving["port"], serving["compute_port"]) == (8101, 8102), "Device/port mismatch")
        validate_bf16_model(env["MODEL_PATH"])
        write(probe / "hardware-only.json", {"scope": "hardware_only", "formal": False,
              "input_sha": sha(path), "adapter_hash": env["INITIAL_ADAPTER_HASH"],
              "devices": [role, compute], "ports": [8101, 8102]})

    launcher = ["bash", "scripts/ordinary/framework_lora_dual4090.sh"]
    if services_only:
        results["prepare"] = "SKIPPED services only"
    else:
        step("prepare", lambda: run("prepare", *launcher, "prepare"), list(results))
    step("preflight", lambda: run("preflight", *launcher, "probe", "preflight",
         "--role-gpu-uuid", env["ROLE_GPU_UUID"], "--compute-gpu-uuid", env["COMPUTE_GPU_UUID"]), ["prepare"])
    if (services_only or results["prepare"].startswith("BLOCKED")) and all(results[k] == "PASS" for k in hardware_checks):
        print("Hardware diagnostics only. Formal preflight remains BLOCKED.", flush=True)
        step("hardware_only", hardware_only, hardware_checks)
        probe = out / "hardware"
        previous = "hardware_only"
        for name in (services if services_only else ("train-step", *services)):
            def diagnostic():
                gpu("ROLE_GPU_UUID")
                gpu("COMPUTE_GPU_UUID")
                if name in ("role-service", "two-card-handoff"):
                    port("ROLE_PORT", 8101)
                if name in ("compute-dev", "two-card-handoff"):
                    port("COMPUTE_PORT", 8102)
                run("hardware-" + name, sys.executable, "scripts/ordinary/framework_lora_dual4090_probe.py",
                    name, "--bundle", probe / "hardware-input.json", "--probe-dir", probe,
                    "--preflight-receipt", probe / "hardware-only.json")
            step("hardware-" + name, diagnostic, ["hardware_only"])
        previous = "preflight"
    else:
        previous = "preflight"
        for name in ("role-service", "compute-dev", "train-step", "two-card-handoff"):
            step(name, lambda: run(name, *launcher, "probe", name), [previous])
            previous = name
    step("nice-contract", lambda: run("nice-contract", *launcher, "probe", "nice-contract"), ["preflight"])
    step("nice_input", lambda: require(Path(env.get("NICE_PROBE_INPUT", "")).is_file(),
                                      "Set NICE_PROBE_INPUT to a trusted local request"))
    step("nice-score", lambda: run("nice-score", *launcher, "probe", "nice-score",
         "--input-pickle", env["NICE_PROBE_INPUT"]), [previous, "nice-contract", "nice_input"])
    collect_errors(out)
    print("Report:", out / "summary.json")
    if services_only:
        return int(any(results.get("hardware-" + k) != "PASS" for k in services))
    return int(any(v != "PASS" for v in results.values()))


if __name__ == "__main__":
    sys.exit(main())
