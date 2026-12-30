#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work="${1:?Pass the new framework-gpu0 directory}"
[[ -f "$work/env.sh" ]] || { echo "Missing env.sh"; exit 2; }
source "$work/env.sh"
# This entry owns a new protocol run. Old ad-hoc recovery and fault injection
# switches must not select another run's evidence.
unset DUAL4090_RESUME_LEVAL_BATCH DUAL4090_RETRY_SHORT_OPERATION
unset SELF_CURATE_PROXY_LEVAL_TOOL_LIMIT SELF_CURATE_RESUME_BUDGET_AUTHORIZATION
unset BUNDLE STATE PROBE_DIR
while IFS= read -r variable; do
  unset "$variable"
done < <(compgen -v SELF_CURATE_FAULT_ || true)
export PYTHONPATH="$PWD/src"
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1
export CUDA_VISIBLE_DEVICES=""
[[ "$ROLE_GPU_UUID" == "$DUAL4090_SERIAL_UUID" && "$COMPUTE_GPU_UUID" == "$DUAL4090_SERIAL_UUID" ]] || exit 2
python -u scripts/ordinary/framework_lora_dual4090_bootstrap.py resume --root "$LAB24_ROOT" --config "$DUAL4090_CONFIG" --steps bindings,bundle,plan 2>&1 | tee "$work/continue-prepare.log"
python -u scripts/ordinary/framework_lora_dual4090_bootstrap.py resume --root "$LAB24_ROOT" --config "$DUAL4090_CONFIG" --steps probes 2>&1 | tee "$work/probes.log"
python scripts/ordinary/framework_lora_dual4090_bootstrap.py check --root "$LAB24_ROOT" --config "$DUAL4090_CONFIG" > "$work/check.log" 2>&1 || { cat "$work/check.log"; exit 2; }
action=run
if [[ -f "$BUNDLE_DIR/run/v3-state.json" ]]; then
  action=resume
  export DUAL4090_AUTO_MEMORY="${DUAL4090_AUTO_MEMORY:-1}"
fi
bash scripts/ordinary/framework_lora_dual4090.sh "$action" 2>&1 | tee -a "$work/run.log" | python -u scripts/ordinary/compact_console.py
