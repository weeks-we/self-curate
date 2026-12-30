#!/usr/bin/env bash
# Launcher helpers for the explicit dual4090 Qwen3-4B LoRA profile.
# Usage:
#   scripts/ordinary/framework_lora_dual4090.sh <env|prepare|plan|probe|initial|run|resume|final|logs|bootstrap> [args]
#   bootstrap passes check|run|resume|step|... to framework_lora_dual4090_bootstrap.py
# Reuses the existing rsi conda environment and lab24 downloaded assets; it
# never downloads models/data or installs packages on its own.
set -euo pipefail

# Match the lab probe on machines where nvcc rejects FlashInfer sampling JIT.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export NO_PROXY="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

ROOT_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_CODE"

CONFIG="${DUAL4090_CONFIG:-configs/ordinary/exp003_knowledge_forms_qwen3_4b_lora_dual4090.json}"
SMOKE_ROOT="${DUAL4090_SMOKE_ROOT:-$HOME/framework-lora-dual4090-qwen3-4b}"
MODEL="${MODEL:-qwen3_4b}"
JOB_ROOT="${JOB_ROOT:-$SMOKE_ROOT/jobs/dual4090/$MODEL}"
RUN_DIR_NAME="${MODEL}-lora_dual4090"
BUNDLE_DIR="${BUNDLE_DIR:-$JOB_ROOT/$RUN_DIR_NAME}"
BUNDLE="${BUNDLE:-$BUNDLE_DIR/bundle/bundle.json}"
STATE="${STATE:-$BUNDLE_DIR/run/v3-state.json}"
ROLE_PORT="${ROLE_PORT:-8101}"
COMPUTE_PORT="${COMPUTE_PORT:-8102}"
ROLE_GPU_UUID="${ROLE_GPU_UUID:-}"
COMPUTE_GPU_UUID="${COMPUTE_GPU_UUID:-}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-rsi}"

die() { echo "ERROR: $*" >&2; exit 2; }

need_uuid() {
  [[ -n "$1" && "$1" == GPU-* ]] || die "$2 must be an explicit GPU-* UUID"
}
need_gpus() {
  if [[ -n "${DUAL4090_SERIAL_UUID:-}" ]]; then
    need_uuid "$DUAL4090_SERIAL_UUID" DUAL4090_SERIAL_UUID
    grep -q 'DUAL4090_SERIAL_UUID' src/self_curate/experiments/ordinary/framework_dual4090.py ||
      die "Update framework_dual4090.py before serial execution"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export DUAL4090_REFRESH_GPUS=1 DUAL4090_NICE_GPUS=1 DUAL4090_TRAIN_GPUS=1
    return
  fi
  need_uuid "$ROLE_GPU_UUID" ROLE_GPU_UUID
  need_uuid "$COMPUTE_GPU_UUID" COMPUTE_GPU_UUID
  [[ "$ROLE_GPU_UUID" != "$COMPUTE_GPU_UUID" ]] || die "ROLE_GPU_UUID and COMPUTE_GPU_UUID must differ"
}
need_job() { [[ -f "$JOB_ROOT/plan.json" ]] || die "Missing $JOB_ROOT/plan.json; run plan first"; }

conda_activate() {
  if [[ -n "${LAB24_ENV:-}" && -d "${LAB24_ENV}" ]]; then
    local base conda_sh
    base="$(conda info --base 2>/dev/null)" || die "conda is unavailable"
    conda_sh="$base/etc/profile.d/conda.sh"
    [[ -f "$conda_sh" ]] || die "conda shell hook missing: $conda_sh"
    # shellcheck disable=SC1090
    source "$conda_sh"
    conda activate "$LAB24_ENV"
  else
    local base conda_sh
    base="$(conda info --base 2>/dev/null)" || die "conda is unavailable"
    conda_sh="$base/etc/profile.d/conda.sh"
    [[ -f "$conda_sh" ]] || die "conda shell hook missing: $conda_sh"
    # shellcheck disable=SC1090
    source "$conda_sh"
    conda activate "$CONDA_ENV_NAME"
    export LAB24_ENV="${CONDA_PREFIX:?conda activate did not set CONDA_PREFIX}"
  fi
  export LAB24_ENV="${CONDA_PREFIX:-$LAB24_ENV}"
  export PYTHONPATH="$ROOT_CODE/src${PYTHONPATH:+:$PYTHONPATH}"
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
}

cmd_env() {
  mkdir -p "$SMOKE_ROOT"
  conda_activate
  python - <<'PY'
import importlib.metadata as md, sys
print("python", sys.version.split()[0], "prefix", sys.prefix)
for name in ("torch","transformers","peft","accelerate","vllm","smolagents","openai","pynvml"):
    try:
        print(name, md.version(name))
    except Exception as exc:
        print(name, "unavailable:", type(exc).__name__)
PY
  python -m pip check
  python -m pip freeze > "$SMOKE_ROOT/dual4090-packages.txt"
  echo "Wrote $SMOKE_ROOT/dual4090-packages.txt"
}

cmd_prepare() {
  conda_activate
  need_gpus
  : "${MODEL_PATH:?Set MODEL_PATH to the fixed local Qwen3-4B directory}"
  : "${TOKENIZER:=${MODEL_PATH}}"
  : "${POOL:?Set POOL to the frozen if-pool.jsonl}"
  : "${LENGTHS:?Set LENGTHS to the model length receipt}"
  : "${BINDINGS:?Set BINDINGS to the verified bindings JSON}"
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
    --output "$BUNDLE_DIR" \
    --rows "$POOL" --lengths "$LENGTHS" \
    --model-path "$MODEL_PATH" --tokenizer "$TOKENIZER" --bindings "$BINDINGS" \
    --world-size 1 \
    --role-gpu-uuid "$ROLE_GPU_UUID" --compute-gpu-uuid "$COMPUTE_GPU_UUID" \
    "${bench_args[@]}" \
    --role-identity-check "$ROLE_IDENTITY_CHECK" \
    --model-key "$MODEL" --model-family qwen3 \
    --revision 1cfa9a7208912126459214e8b04321603b3df60c \
    --skill format --skill lexical --skill length --skill case \
    --skill language --skill punctuation --skill composition \
    --skill required_content --skill boundary \
    --role-endpoint "http://127.0.0.1:${ROLE_PORT}/v1" --role-model-id lora-role \
    --initial-adapter "$INITIAL_ADAPTER" --initial-adapter-hash "$INITIAL_ADAPTER_HASH" \
    --scoring-assets "$SCORING_ASSETS"
}

cmd_plan() {
  conda_activate
  python -m self_curate.experiments.ordinary.exp003_six_run plan \
    --root "$JOB_ROOT" --models "$MODEL" --profiles lora_dual4090 \
    --config "lora_dual4090=$CONFIG"
  python -m self_curate.experiments.ordinary.exp003_six_run validate \
    --plan "$JOB_ROOT/plan.json"
}

cmd_probe() {
  conda_activate
  need_gpus
  export CUDA_VISIBLE_DEVICES=""
  export PROBE_DIR="${PROBE_DIR:-$BUNDLE_DIR/probes}"
  local sub="${1:-preflight}"
  shift || true
  local extra=()
  case "$sub" in
    preflight|nice-contract) ;;
    *) extra+=(--preflight-receipt "$PROBE_DIR/preflight.json") ;;
  esac
  python scripts/ordinary/framework_lora_dual4090_probe.py "$sub" \
    --bundle "$BUNDLE" --probe-dir "$PROBE_DIR" "${extra[@]}" "$@"
}

cmd_initial() {
  conda_activate
  need_gpus
  need_job
  export CUDA_VISIBLE_DEVICES=""
  local out="${INITIAL_BENCH_OUT:-$SMOKE_ROOT/benchmarks/initial}"
  python scripts/ordinary/framework_lora_dual4090_bench.py \
    --bundle "$BUNDLE" --stage initial --output "$out" "$@"
}

cmd_run() {
  conda_activate
  need_gpus
  need_job
  export CUDA_VISIBLE_DEVICES=""
  python -m self_curate.experiments.ordinary.exp003_six_run run \
    --plan "$JOB_ROOT/plan.json" --bundle-root "$JOB_ROOT" \
    --models "$MODEL" --profiles lora_dual4090 "$@"
}

cmd_resume() {
  conda_activate
  need_gpus
  need_job
  export CUDA_VISIBLE_DEVICES=""
  python -m self_curate.experiments.ordinary.exp003_six_run run \
    --plan "$JOB_ROOT/plan.json" --bundle-root "$JOB_ROOT" \
    --models "$MODEL" --profiles lora_dual4090 --resume "$@"
}

cmd_final() {
  conda_activate
  need_gpus
  need_job
  export CUDA_VISIBLE_DEVICES=""
  local out="${FINAL_BENCH_OUT:-$SMOKE_ROOT/benchmarks/final}"
  python scripts/ordinary/framework_lora_dual4090_bench.py \
    --bundle "$BUNDLE" --stage final --state "$STATE" --output "$out" "$@"
}

cmd_logs() {
  echo "run dir: $BUNDLE_DIR/run"
  echo "progress log: $BUNDLE_DIR/run/progress.log"
  echo "dual events: $BUNDLE_DIR/run/dual4090/events.jsonl"
  echo "startup receipt: $BUNDLE_DIR/run/dual4090/startup-receipt.json"
  echo "cost receipt: $BUNDLE_DIR/run/dual4090/gpu-cost.json"
  if [[ -f "$BUNDLE_DIR/run/dual4090/events.jsonl" ]]; then
    tail -n 30 "$BUNDLE_DIR/run/dual4090/events.jsonl"
  fi
}

if [[ -n "${DUAL4090_SERIAL_UUID:-}" ]]; then
  case "${1:-}" in
    run|resume|initial|final|logs|env) ;;
    *) die "Serial mode uses an existing bundle only. Dual probes and preparation are disabled." ;;
  esac
fi
case "${1:-}" in
  bootstrap)
    shift
    export CUDA_VISIBLE_DEVICES=""
    conda_activate
    python scripts/ordinary/framework_lora_dual4090_bootstrap.py "$@"
    ;;
  env) shift; cmd_env "$@" ;;
  prepare) shift; cmd_prepare "$@" ;;
  plan) shift; cmd_plan "$@" ;;
  probe) shift; cmd_probe "$@" ;;
  initial) shift; cmd_initial "$@" ;;
  run) shift; cmd_run "$@" ;;
  resume) shift; cmd_resume "$@" ;;
  final) shift; cmd_final "$@" ;;
  logs) shift; cmd_logs "$@" ;;
  *) die "Usage: $0 {env|prepare|plan|probe|initial|run|resume|final|logs|bootstrap} [args]" ;;
esac
