"""Explicit trusted local IF grading for dual4090 only. No container isolation."""
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

from .common import read, rows

KEYS = ("ifbench", "multi_if", "ifscale")


def command(profile, key, root, tasks, predictions, output):
    if (profile != "framework_lora_dual4090" or key not in KEYS
            or os.environ.get("DUAL4090_IF_GRADER") != "local_python"):
        raise ValueError("Local Python grading requires explicit dual4090 IF opt-in")
    python = os.environ.get("DUAL4090_GRADER_PYTHON") or sys.executable
    return [python, "-B", "-s", "-m", "self_curate.experiments.ordinary.lab_if_grader", "worker", key,
            *[str(Path(x).resolve()) for x in (root, tasks, predictions, output)]]


def run(cmd, log, cancel=None):
    with tempfile.TemporaryDirectory() as tmp, Path(log).open("a", encoding="utf8") as stream:
        env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "SYSTEMROOT", "NLTK_DATA",
               "PYTHAINLP_DATA", "LANG") if k in os.environ}
        env.update(HOME=tmp, TMPDIR=tmp, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="",
                   HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHAINLP_OFFLINE="1",
                   PYTHAINLP_READ_ONLY="1", PYTHONPATH=str(Path(__file__).resolve().parents[3]))
        with subprocess.Popen(cmd, cwd=tmp, stdout=stream, stderr=subprocess.STDOUT, env=env) as proc:
            try:
                while proc.poll() is None:
                    if cancel is not None and cancel.is_set():
                        raise RuntimeError("Local IF grading cancelled")
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        continue
                if proc.returncode:
                    raise RuntimeError("Local IF grader failed, inspect " + str(log))
            finally:
                if proc.poll() is None:
                    proc.kill()


def check_graders(layout, roots):
    from .framework_dual4090_bootstrap import _grader_candidates, PROFILE
    candidates = _grader_candidates(layout)
    manifest = read(layout.if_benchmarks / "manifest.json")["benchmarks"]
    failures = []
    for key in KEYS:
        try:
            root = Path(roots[key]).resolve()
            repo = (layout.root / "assets/graders" / key).resolve()
            if not root.is_relative_to(repo):
                raise ValueError("Expected pinned checkout under " + str(repo))
            def git(*args):
                return subprocess.check_output(["git", "--no-optional-locks", "-C", str(repo),
                                                *args], text=True).strip()
            if git("rev-parse", "HEAD") != candidates[key][3] or git("status", "--porcelain"):
                raise ValueError("Wrong revision or modified checkout: " + str(repo))
            log = layout.smoke_root / "logs" / ("local-grade-" + key + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = command(PROFILE, key, root, manifest[key]["path"], log.parent, log.parent)
            cmd[5] = "test"
            try:
                run(cmd, log)
            except RuntimeError as exc:
                raise RuntimeError(f"{exc}: {log.read_text(encoding='utf8', errors='replace').strip().splitlines()[-1:]}") from exc
            print("PASS local IF sample", key, flush=True)
        except Exception as exc:
            failures.append(f"{key}: {exc}")
    if failures:
        raise RuntimeError("\n".join(failures))


def _load_ifbench(root, tmp):
    # evaluation_lib.py is at checkout level; its imports live in ifbench/.
    # Upstream creates a data cache beside instructions.py at import time.
    checkout = Path(root).resolve()
    package = checkout / "ifbench"
    if not (package / "instructions_registry.py").is_file():
        raise ImportError(f"Missing pinned IFBench package under {package}")
    copy = Path(tmp) / "ifbench"
    shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__", ".nltk_data"))
    (copy / "__init__.py").touch(exist_ok=True)
    sys.path.insert(0, str(tmp))
    from ifbench import instructions_registry
    if Path(instructions_registry.__file__).resolve() != copy / "instructions_registry.py":
        raise ImportError("IFBench registry resolved outside the selected checkout")


def worker(mode, key, root, tasks, predictions, output):
    if key not in KEYS or mode not in ("test", "worker"):
        raise ValueError("Unsupported local IF task")
    from .grade import grade, if_grade
    if key == "ifbench":
        with tempfile.TemporaryDirectory() as tmp:
            _load_ifbench(root, tmp)
            if mode == "worker":
                grade(key, tasks, predictions, output, grader_root=root)
            else:
                if_grade(key, next(iter(rows(tasks))), ["Local diagnostic."], root)
        return
    if mode == "worker":
        grade(key, tasks, predictions, output, grader_root=root)
    else:
        task = next(iter(rows(tasks)))
        if key == "ifscale":
            from .ifscale import grade as grade_scale
            grade_scale(task, "Local diagnostic.", root)
        else:
            if_grade(key, task, ["Local diagnostic."] * (3 if key == "multi_if" else 1), root)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        from .framework_dual4090_bootstrap import _layout, resolve_grader_roots
        layout = _layout()
        roots, missing = resolve_grader_roots(layout)
        if missing:
            raise ValueError("Missing IF grader roots: " + str(list(missing)))
        check_graders(layout, roots)
    else:
        worker(*sys.argv[1:])
