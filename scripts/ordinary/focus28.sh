#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src" DUAL4090_AUTO_MEMORY=1
unset DUAL4090_RESUME_UUID DUAL4090_DEVICE_RUN BUNDLE STATE SELF_CURATE_REUSE_INITIAL_DEV
mode=${1:-new}
old="$PWD/lab24/framework-gpu0-exLbqWRK"
case "$mode" in
  new)
    log=$(mktemp "$PWD/lab24/focus-prepare-XXXXXXXX")
    bash scripts/ordinary/prepare_gpu0_framework.sh 2>&1 | tee "$log"
    work=$(sed -n 's/^New preparation directory //p' "$log")
    [[ -n "$work" && "$work" != "$old" ]]
    touch "$work/focus28"
    ;;
  resume|bench) work=$(cd "${2:?supply framework root}" && pwd -P) ;;
  *) exit 2 ;;
esac
source "$work/env.sh"
[[ "$DUAL4090_SMOKE_ROOT" == "$work" && "$BUNDLE_DIR" == "$work/"* ]]
run="$BUNDLE_DIR/run"
export DUAL4090_CALIBRATE_RUN="$run"
if [[ "$mode" != bench ]]; then
  [[ -f "$work/focus28" && "$work" != "$old" ]]
  prior="$old/jobs/dual4090/qwen3_4b/qwen3_4b-lora_dual4090/run/initial-dev-report.json"
  if [[ -f "$prior" ]]; then export SELF_CURATE_REUSE_INITIAL_DEV="$prior"; fi
  echo "Independent run $work"
  if [[ -f "$run/v3-state.json" ]]; then
    cmd=(bash scripts/ordinary/resume_gpu.sh 0 "$work")
  else
    cmd=(bash scripts/ordinary/run_gpu0_framework.sh "$work")
  fi
  session=$(mktemp "$work/session-XXXXXXXX")
  if ! "${cmd[@]}" 2>&1 | tee "$session"; then
    [[ -f "$run/v3-state.json" && ! -e "$run/framework-training-authorization.json" ]]
    grep -Fq 'Server training requires explicit approval in the effective config before launch' "$session"
    python scripts/ordinary/authorize_framework_training.py --run "$run" --approve
    bash scripts/ordinary/resume_gpu.sh 0 "$work"
  fi
fi
unset SELF_CURATE_REUSE_INITIAL_DEV
for i in 1 2 3; do
  echo "Benchmark M$i IFBench MultiIF IFScale"
  FINAL_BENCH_OUT="$work/benchmarks/M$i" bash scripts/ordinary/framework_lora_dual4090.sh final --round-index "$i" --resume
done
echo "$work/benchmarks"
