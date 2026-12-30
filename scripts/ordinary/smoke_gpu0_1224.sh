#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* && "$uuid" != *$'\n'* ]]
export CUDA_VISIBLE_DEVICES="$uuid"
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/src"
lab="$PWD/lab24"
model="$lab/assets/models/qwen3_4b"
old="$lab/dual4090/jobs/dual4090/qwen3_4b/qwen3_4b-lora_dual4090/run"
nvidia-smi -i "$uuid" --query-gpu=index,name,uuid,memory.free --format=csv
pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$pids" ]]; then echo "GPU 0 busy: $pids"; exit 2; fi
work=$(mktemp -d "$lab/guided-gpu0-XXXXXXXX")
echo "Output directory: $work"
python - "$work" <<'PY'
import hashlib,shutil,sys
from pathlib import Path
expected="c60b396aa0f4b8543d916bbc82364ba65e52c454f229dae0e2a69bfca585ad03"
if hashlib.sha256(Path("src/self_curate/resources/teacher_prompts.en.json").read_bytes()).hexdigest()!=expected:
    sys.exit("Prompt hash mismatch. Check uploaded version.")
root=Path(sys.argv[1])/"runtime"
for folder in ("src/self_curate","configs/ordinary"):
    shutil.copytree(folder,root/folder,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
entry=Path("scripts/ordinary/guided_role_acceptance.py")
(root/entry.parent).mkdir(parents=True)
shutil.copyfile(entry,root/entry)
cfg=root/"configs/ordinary"
old="bbec9478b0d835465013a00a0bc748827d04dadfdb38814faaaa19240fa8ee54"
for p in [*cfg.glob("*knowledge_forms*.json"),cfg/"guided_forms.json"]:
    raw=p.read_bytes()
    if raw.count(old.encode())+raw.count(expected.encode())!=1:
        sys.exit(f"Unexpected prompt binding: {p.name}")
    raw=raw.replace(old.encode(),expected.encode())
    if p.name=="guided_forms.json":
        raw=raw.replace(b"b9359928008bef6271bcd8c4a885b9b0d894b7889569fae8ca2bf215040e0c89",
                        b"256ecd051210687f1d58711a12650e99e6476056cda97ec6b53f210b0e309113")
    p.write_bytes(raw)
PY
cd "$work/runtime"
export PYTHONPATH="$PWD/src"
CUDA_VISIBLE_DEVICES="" python - <<'PY'
from self_curate.experiments.ordinary.model_profiles import validate_repo_configs
from self_curate.experiments.ordinary.guided_acceptance_evidence import load_acceptance_config
load_acceptance_config("configs/ordinary/guided_acceptance_knowledge_forms.json")
print("Repository preflight PASS", validate_repo_configs()["count"])
PY
export GUIDED_ACCEPT_LEGACY_INITIAL_DESIGN=1
rc=0
python -u scripts/ordinary/guided_role_acceptance.py --config configs/ordinary/guided_acceptance_knowledge_forms.json \
  --model-profile qwen3_4b --model-path "$model" --tokenizer "$model" \
  --pool "$lab/if-pool.jsonl" --source-run "$old" --gpu-uuid "$uuid" \
  --adapter "$lab/initial/qwen3_4b/adapter" --role-model-id lora-role \
  --port 8131 --output "$work/results" 2>&1 | tee "$work/console.log" || rc=$?
python - "$work" <<'PY'
import json,sys
from pathlib import Path
root = Path(sys.argv[1])
path = root/"results/result.json"
lines = [str(root)]
if path.is_file():
    r = json.loads(path.read_text(encoding="utf8"))
    lines.append(f"status={r.get('status')} cleanup={(r.get('service_stop') or {}).get('cleanup_verified')}")
    for name, case in [("overall",r), *(r.get("cases") or {}).items()]:
        checks = case.get("checks") or {}
        stage = checks.get("program_stage","")
        failure = case.get("failure") or {}
        if name != "overall" and case.get("status") != "passed":
            detail = root/"results"/"cases"/name/"case-result.json"
            if detail.is_file():
                error = json.loads(detail.read_text(encoding="utf8")).get("error")
                if error:
                    lines.append(name+" original_error="+json.dumps(error,ensure_ascii=False)[:3000])
        if name == "overall" and not failure:
            continue
        lines.append(f"{name} {case.get('status')} requests={case.get('chat_completion_request_count')} {stage} "+json.dumps(failure,ensure_ascii=False))
        for row in case.get("wire_sequence") or []:
            calls = [c.get("name") for c in row.get("model_tool_calls") or []]
            lines.append(f"  #{row.get('http_seq')} {row.get('stage')} {row.get('mode')} required={row.get('required_tool')} calls={calls} finish={row.get('finish_reason')}")
        if stage == "initial_program":
            lines.append("Legacy parent: inner_revision NOT exercised.")
else:
    lines.append("Missing result.json. Check console.log.")
out=root/"diagnostics.txt"
out.write_text(chr(10).join(lines)+chr(10),encoding="utf8")
print(out.read_text(encoding="utf8"),"Diagnostics:",out)
PY
exit "$rc"
