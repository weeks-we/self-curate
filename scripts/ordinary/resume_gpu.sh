#!/usr/bin/env bash
# Usage: bash scripts/ordinary/resume_gpu.sh INDEX_OR_UUID RUN_ROOT
set -euo pipefail
cd "$(dirname "$0")/../.."
device="${1:?Specify a GPU index or UUID}"
work="$(cd "${2:?Specify the existing framework directory}" && pwd -P)"
[[ "$device" =~ ^[0-9]+$ || "$device" =~ ^GPU-[0-9a-fA-F-]+$ ]] || exit 2
source "$work/env.sh"
unset DUAL4090_RESUME_LEVAL_BATCH DUAL4090_RETRY_SHORT_OPERATION BUNDLE STATE PROBE_DIR
unset SELF_CURATE_PROXY_LEVAL_TOOL_LIMIT SELF_CURATE_RESUME_BUDGET_AUTHORIZATION
while IFS= read -r key; do unset "$key"; done < <(compgen -v SELF_CURATE_FAULT_ || true)
[[ "$ROLE_GPU_UUID" == "$DUAL4090_SERIAL_UUID" && "$COMPUTE_GPU_UUID" == "$DUAL4090_SERIAL_UUID" ]] || exit 2
run="$(cd "$BUNDLE_DIR/run" && pwd -P)"
[[ "$run" == "$work/"* && -f "$run/v3-state.json" ]] || { echo "Missing matching resume state"; exit 2; }
grep -q DUAL4090_RESUME_UUID src/self_curate/experiments/ordinary/framework_dual4090.py
grep -q DUAL4090_RESUME_UUID src/self_curate/experiments/ordinary/gpu_ownership.py
target="$(nvidia-smi -i "$device" --query-gpu=uuid --format=csv,noheader)"
[[ "$target" =~ ^GPU-[0-9a-fA-F-]{36}$ ]] || exit 2
nvidia-smi -i "$target" --query-gpu=index,name,uuid,memory.free --format=csv
export DUAL4090_DEVICE_RUN="$run" DUAL4090_RESUME_UUID="$target"
export DUAL4090_AUTO_MEMORY=1 PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
export DUAL4090_CALIBRATE_RUN="$run"
# Reuse published refresh records; audit unused per-sample scoring archives only
# when explicitly requested with SELF_CURATE_RECOVERY_AUDIT=full.
export SELF_CURATE_RECOVERY_AUDIT="${SELF_CURATE_RECOVERY_AUDIT:-consumed}"
bash scripts/ordinary/framework_lora_dual4090.sh resume 2>&1 |
  tee -a "$work/run.log" | python -u scripts/ordinary/compact_console.py
