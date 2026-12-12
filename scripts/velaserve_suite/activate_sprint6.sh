#!/usr/bin/env bash
# Activate the continuation and spare-GPU pool after the mixed smoke is launched.
set -euo pipefail
phase6=${1:?frozen phase6 root}
phase5=${2:?phase5 work directory}
source="$phase6/source"
suite="$source/scripts/velaserve_suite"
sg=/home/lyh/vela-g0-scale-20261130/g1-sglang-0523/venv/bin/python
ssd=/tmp/vela-g0-ssd-20261130.q9cdF7
cd "$phase6"
test -s revision
test -s manifest.json
test -s "$phase5/approved-gate.json"
test -s "$phase5/smoke.log"
test -f gates/panel.py
df -P -B1 / /home | awk 'NR>1 && $4<=10000000000 {bad=1} END {exit bad}'

find_screen() {
    { screen -ls || true; } | awk -v name="$1" '$1 ~ ("[.]" name "$") && /Attached|Detached/ {print $1}'
}

prior=/tmp/vela_serve_v3/phase5b
for role in serving training; do
    id=$(find_screen "vela_phase5b_$role")
    if [[ -n "$id" ]] && [[ ! -s "$prior/gates.ready" ]] && ! grep -q 'acquired GPU' "$prior/queue-$role.log"; then
        screen -S "$id" -X quit
        printf '%s replaced waiting-only screen %s\n' "$(date -Is)" "$id"
    fi
done

export PYTHONPATH="$source:$phase6/gates" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_HOME="$ssd/g1-cuda-components-13.0/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.6 FLASHINFER_CUDA_ARCH_LIST=8.6
export TRITON_CACHE_DIR="$ssd/g1-native/triton" XDG_CACHE_HOME="$ssd/g1-native/xdg-cache"
export FLASHINFER_WORKSPACE_BASE="$ssd/g1-native/flashinfer" VLLM_CACHE_ROOT=/tmp/vllm-cache

if [[ -z "$(find_screen vela_phase6_continue)" && ! -f "$phase5/continuation.exit" ]]; then
    screen -dmS vela_phase6_continue bash "$suite/continue_phase5_sprint6.sh" "$phase5" "$source" "$phase6"
fi
for device in 0 1 2 3; do
    name=vela_phase6_gpu"$device"
    [[ -z "$(find_screen "$name")" ]] || continue
    flags=()
    if [[ "$device" == 3 ]]; then flags+=(--require-model); fi
    screen -dmS "$name" bash -c '
        set -euo pipefail
        root=$1; shift
        exec >>"$root/worker-$1.log" 2>&1
        gpu=$1; python=$2; shift 2
        exec "$python" "$root/source/scripts/velaserve_suite/phase6_pool.py" --root "$root" --source "$root/source" --gpu "$gpu" "$@"
    ' _ "$phase6" "$device" "$sg" --release "$phase5/release.json" "${flags[@]}"
done
screen -ls | grep vela_phase6
