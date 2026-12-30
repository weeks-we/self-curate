#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src"
export LAB24_ROOT="$PWD/lab24"
export LAB24_ENV="${CONDA_PREFIX:?Activate rsi first}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export DUAL4090_SERIAL_UUID="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export ROLE_GPU_UUID="$DUAL4090_SERIAL_UUID" COMPUTE_GPU_UUID="$DUAL4090_SERIAL_UUID"
export CUDA_VISIBLE_DEVICES=""
export DUAL4090_REFRESH_GPUS=1 DUAL4090_NICE_GPUS=1 DUAL4090_TRAIN_GPUS=1
export DUAL4090_IF_GRADER=local_python
export IFBENCH_GRADER_ROOT="$LAB24_ROOT/assets/graders/ifbench"
export MULTI_IF_GRADER_ROOT="$LAB24_ROOT/assets/graders/multi_if"
export IFSCALE_GRADER_ROOT="$LAB24_ROOT/assets/graders/ifscale"
export NLTK_DATA="$LAB24_ROOT/nltk_data"
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export DUAL4090_SMOKE_ROOT="$(mktemp -d "$LAB24_ROOT/framework-gpu0-XXXXXXXX")"
export JOB_ROOT="$DUAL4090_SMOKE_ROOT/jobs/dual4090/qwen3_4b"
export BUNDLE_DIR="$JOB_ROOT/qwen3_4b-lora_dual4090"
export BINDINGS="$DUAL4090_SMOKE_ROOT/bindings-qwen3_4b.json"
export DUAL4090_CONFIG="$DUAL4090_SMOKE_ROOT/config.json"
export ROLE_PORT=8141 COMPUTE_PORT=8142
python - <<'PY'
import hashlib,json,os
from pathlib import Path
root=Path(os.environ["DUAL4090_SMOKE_ROOT"])
config=json.loads(Path("configs/ordinary/exp003_knowledge_forms_qwen3_4b_lora_dual4090.json").read_text())
config["guided_forms"]["resource_sha256"]=hashlib.sha256(Path("src/self_curate/resources/teacher_prompts.en.json").read_bytes()).hexdigest()
Path(os.environ["DUAL4090_CONFIG"]).write_text(json.dumps(config,indent=2)+"\n")
keys=["LAB24_ROOT","LAB24_ENV","DUAL4090_SERIAL_UUID","ROLE_GPU_UUID","COMPUTE_GPU_UUID",
      "CUDA_DEVICE_ORDER","CUDA_VISIBLE_DEVICES","DUAL4090_REFRESH_GPUS","DUAL4090_NICE_GPUS",
      "DUAL4090_TRAIN_GPUS","DUAL4090_IF_GRADER","IFBENCH_GRADER_ROOT","MULTI_IF_GRADER_ROOT",
      "IFSCALE_GRADER_ROOT","NLTK_DATA","DUAL4090_SMOKE_ROOT","JOB_ROOT","BUNDLE_DIR","BINDINGS",
      "DUAL4090_CONFIG","ROLE_PORT","COMPUTE_PORT","NO_PROXY","no_proxy","HF_HUB_OFFLINE","HF_DATASETS_OFFLINE"]
import shlex
(root/"env.sh").write_text("".join("export "+k+"="+shlex.quote(os.environ[k])+"\n" for k in keys))
print("New preparation directory",root)
PY
python -u scripts/ordinary/framework_lora_dual4090_bootstrap.py run --root "$LAB24_ROOT" --config "$DUAL4090_CONFIG" --steps bindings,bundle,plan 2>&1 | tee "$DUAL4090_SMOKE_ROOT/prepare.log"
python scripts/ordinary/framework_lora_dual4090_bootstrap.py check --root "$LAB24_ROOT" --config "$DUAL4090_CONFIG" 2>&1 | tee "$DUAL4090_SMOKE_ROOT/check.log"
echo "Preparation only. Review check.log before GPU probes."
