#!/usr/bin/env bash
# Lightweight launcher helpers for the explicit lab24 Qwen3-4B LoRA profile.
# Usage: scripts/ordinary/framework_lora_lab24.sh <env|prepare|plan|run|resume|probe>
set -euo pipefail

ROOT_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_CODE"
CONFIG="${LAB24_CONFIG:-configs/ordinary/exp003_knowledge_forms_qwen3_4b_lora_lab24.json}"
SMOKE_ROOT="${SMOKE_ROOT:-$HOME/framework-lora-lab24-qwen3-4b}"
ENV_DIR="${LAB24_ENV:-$SMOKE_ROOT/conda-env}"
MODEL="${MODEL:-qwen3_4b}"
GPU_UUID="${GPU_UUID:-}"
ROLE_PORT="${ROLE_PORT:-8101}"
JOB_ROOT="${JOB_ROOT:-$SMOKE_ROOT/jobs/${LANE:-lab24}/$MODEL}"

die() { echo "ERROR: $*" >&2; exit 2; }
need_gpu() { [[ -n "$GPU_UUID" && "$GPU_UUID" == GPU-* ]] || die "Set GPU_UUID to one explicit idle GPU UUID"; }
need_job() { [[ -f "$JOB_ROOT/plan.json" ]] || die "Missing $JOB_ROOT/plan.json; run plan first"; }

conda_activate() {
  local conda_sh
  conda_sh="$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh" || die "conda is unavailable"
  [[ -f "$conda_sh" ]] || die "conda shell hook missing: $conda_sh"
  # shellcheck disable=SC1090
  source "$conda_sh"
  conda activate "$ENV_DIR"
}

cmd_env() {
  mkdir -p "$SMOKE_ROOT"
  if [[ ! -d "$ENV_DIR" ]]; then
    conda create -p "$ENV_DIR" python=3.11 pip -y
  fi
  conda_activate
  python -m pip install '.[server,ordinary]'
  python -m pip check
  python -m pip freeze > "$SMOKE_ROOT/framework-packages.txt"
  python - <<'PY'
import sys, torch, transformers, peft, accelerate
print("python", sys.version.split()[0], "torch", torch.__version__,
      "transformers", transformers.__version__, "peft", peft.__version__,
      "accelerate", accelerate.__version__)
PY
}

cmd_prepare() {
  conda_activate
  need_gpu
  : "${MODEL_PATH:?Set MODEL_PATH to the fixed local Qwen3-4B directory}"
  : "${TOKENIZER:=$MODEL_PATH}"
  : "${POOL:?Set POOL to the frozen if-pool.jsonl}"
  : "${LENGTHS:?Set LENGTHS to the model length receipt}"
  : "${BINDINGS:?Set BINDINGS to the verified lab24 bindings JSON}"
  : "${ROLE_IDENTITY_CHECK:?Set ROLE_IDENTITY_CHECK to a real site module:function}"
  : "${INITIAL_ADAPTER:?Set INITIAL_ADAPTER to the verified initial LoRA adapter}"
  : "${INITIAL_ADAPTER_HASH:?Set INITIAL_ADAPTER_HASH from initial-model.json}"
  : "${SCORING_ASSETS:?Set SCORING_ASSETS to the imported matching Adam asset.json}"
  : "${BENCHMARK_IDS:?Set BENCHMARK_IDS to a verified benchmark-excluded ID file}"
  mkdir -p "$JOB_ROOT"
  local bench_args=()
  while IFS= read -r id; do
    [[ -n "$id" ]] && bench_args+=(--benchmark-id "$id")
  done < "$BENCHMARK_IDS"
  python -m self_curate.experiments.ordinary.framework_prepare \
    --config "$CONFIG" \
    --output "$JOB_ROOT/$MODEL-lora_lab24" \
    --rows "$POOL" --lengths "$LENGTHS" \
    --model-path "$MODEL_PATH" --tokenizer "$TOKENIZER" --bindings "$BINDINGS" \
    --world-size 1 --gpu-uuid "$GPU_UUID" "${bench_args[@]}" \
    --role-identity-check "$ROLE_IDENTITY_CHECK" \
    --model-key "$MODEL" --model-family qwen3 \
    --revision 1cfa9a7208912126459214e8b04321603b3df60c \
    --skill format --skill lexical --skill length --skill case \
    --skill language --skill punctuation --skill composition \
    --skill required_content --skill boundary \
    --role-endpoint "http://127.0.0.1:$ROLE_PORT/v1" --role-model-id lora-role \
    --initial-adapter "$INITIAL_ADAPTER" --initial-adapter-hash "$INITIAL_ADAPTER_HASH" \
    --scoring-assets "$SCORING_ASSETS"
}

cmd_plan() {
  conda_activate
  python -m self_curate.experiments.ordinary.exp003_six_run plan \
    --root "$JOB_ROOT" --models qwen3_4b --profiles lora_lab24 \
    --config "lora_lab24=$CONFIG"
  python -m self_curate.experiments.ordinary.exp003_six_run validate \
    --plan "$JOB_ROOT/plan.json"
}

cmd_run() {
  conda_activate
  need_gpu
  need_job
  export CUDA_VISIBLE_DEVICES="$GPU_UUID"
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  python -m self_curate.experiments.ordinary.exp003_six_run run \
    --plan "$JOB_ROOT/plan.json" --bundle-root "$JOB_ROOT" \
    --models qwen3_4b --profiles lora_lab24
}

cmd_resume() {
  conda_activate
  need_gpu
  need_job
  export CUDA_VISIBLE_DEVICES="$GPU_UUID"
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  python -m self_curate.experiments.ordinary.exp003_six_run run \
    --plan "$JOB_ROOT/plan.json" --bundle-root "$JOB_ROOT" \
    --models qwen3_4b --profiles lora_lab24 --resume
}

cmd_probe() {
  conda_activate
  need_gpu
  local bundle="${BUNDLE:-$JOB_ROOT/$MODEL-lora_lab24/bundle/bundle.json}"
  local probe="${PROBE_DIR:-$SMOKE_ROOT/probes/$(date -u +%Y%m%dT%H%M%SZ)}"
  local sub="${1:-preflight}"
  shift || true
  local probe_args=(--bundle "$bundle" --probe-dir "$probe")
  case "$sub" in
    preflight|service|reload) probe_args+=(--gpu-uuid "$GPU_UUID" --port "$ROLE_PORT") ;;
    train-step) probe_args+=(--gpu-uuid "$GPU_UUID") ;;
    nice-contract) ;;
    *) die "Unknown lab24 probe subcommand: $sub" ;;
  esac
  python scripts/ordinary/framework_lora_lab24_probe.py "$sub" \
    "${probe_args[@]}" "$@"
}

case "${1:-}" in
  env) shift; cmd_env "$@" ;;
  prepare) shift; cmd_prepare "$@" ;;
  plan) shift; cmd_plan "$@" ;;
  run) shift; cmd_run "$@" ;;
  resume) shift; cmd_resume "$@" ;;
  probe) shift; cmd_probe "$@" ;;
  *) die "Usage: $0 {env|prepare|plan|run|resume|probe} [args]" ;;
esac
