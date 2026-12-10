#!/usr/bin/env bash
# Guard the two Sprint 5a campaign lanes on their physical GPU.
set -euo pipefail
root=${VELA_PHASE5A_ROOT:-/tmp/vela_serve_v3/phase5a}
role=${1:?serving or training}
gpu=${2:?physical GPU index}
sg=/home/lyh/vela-g0-scale-20261130/g1-sglang-0523/venv/bin/python
ssd=/tmp/vela-g0-ssd-20261130.q9cdF7
export_dir=/tmp/vela_serve_v3/exports/pavb_unified_v3
suite="$root/source/scripts/velaserve_suite"
case "$role" in serving|training) ;; *) exit 2 ;; esac
[[ "$gpu" =~ ^[0-3]$ ]] || exit 2
cd "$root"
test -s revision
test -s manifest.json
mkdir -p "$root/baseline" "$root/unified" "$root/paper"
exec 9> "$root/$role.lock"
flock -n 9
exec >> "$root/queue-$role.log" 2>&1

room() {
    df -P -B1 / /home | awk 'NR>1 && $4<=12000000000 {bad=1} END {exit bad}'
}

idle() {
    local device=$1 pids memory
    pids=$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    memory=$(nvidia-smi -i "$device" --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    [[ -z "$pids" && "$memory" =~ ^[0-9]+$ && "$memory" -lt 500 ]]
}

old_queue_active() {
    { screen -ls || true; } | awk '$1 ~ /[.]vela_phase34_(serving|mixed)$/ {found=1} END{exit !found}'
}

preferred=$gpu
case "$role" in serving) peer=1 ;; training) peer=0 ;; esac
gpu=
while [[ -z "$gpu" ]]; do
    if room && ! old_queue_active; then
        for candidate in "$preferred" 2 3 "$peer"; do
            [[ "$candidate" =~ ^[0-3]$ ]] || continue
            idle "$candidate" || continue
            exec 8> "/tmp/vela_serve_v3/.sprint5a-gpu-$candidate.lock"
            if flock -n 8 && idle "$candidate" && room; then
                gpu=$candidate
                break
            fi
            exec 8>&-
        done
    fi
    if [[ -z "$gpu" ]]; then
        printf '%s waiting for GPU %s or an idle spare, predecessor queues, and disk floor\n' "$(date -Is)" "$preferred"
        sleep 5
    fi
done

printf '%s acquired GPU %s for %s at %s\n' "$(date -Is)" "$gpu" "$role" "$(cat revision)"
nvidia-smi -i "$gpu" --query-gpu=index,uuid,memory.used,memory.total --format=csv
df -P -B1 / /home
export CUDA_VISIBLE_DEVICES="$gpu" VELA_SUITE_PHYSICAL_GPU="$gpu"
export PYTHONPATH="$root/source:$root/gates" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_HOME="$ssd/g1-cuda-components-13.0/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.6 FLASHINFER_CUDA_ARCH_LIST=8.6
export TRITON_CACHE_DIR="$ssd/g1-native/triton" XDG_CACHE_HOME="$ssd/g1-native/xdg-cache"
export FLASHINFER_WORKSPACE_BASE="$ssd/g1-native/flashinfer"
cd "$root/source"

aggregate() (
    flock 7
    local python
    for python in "$sg" /home/lyh/miniforge3/envs/c1vllm/bin/python /usr/bin/python3; do
        if "$python" -c 'import matplotlib' >/dev/null 2>&1; then
            "$python" "$suite/aggregate.py" "$root/baseline" "$root/paper" \
                --manifest "$root/manifest.json" --upgraded "$root/unified"
            return
        fi
    done
    "$sg" "$suite/aggregate.py" "$root/baseline" "$root/paper" \
        --manifest "$root/manifest.json" --upgraded "$root/unified" --no-plots
) 7>"$root/paper.lock"

run_benchmarks() {
    local mode=$1 dest=$2 rc=0
    shift 2
    "$sg" "$suite/campaign.py" --manifest "$root/manifest.json" --source "$root/source" \
        --mode "$mode" --gpu "$gpu" --output-dir "$dest" "$@" || rc=$?
    printf '%s\n' "$rc" > "$root/$mode.exit"
    aggregate
    return "$rc"
}

runtime_prerequisite() (
    flock 6
    local rc=0
    if [[ ! -s "$root/gates.exit" ]]; then
        VELA_GATE_GPU="$gpu" bash "$root/gates/queue.sh" serving || rc=$?
        printf '%s\n' "$rc" > "$root/gates.exit"
    fi
    "$sg" "$suite/gates.py" "$root/gates" "$root/gates-status.json"
    [[ "$(cat "$root/gates.exit")" == 0 ]]
) 6>"$root/gates.lock"

if [[ "$role" == training ]]; then
    smoke=()
    prior=/tmp/vela_serve_v3/phase34
    if [[ -s "$prior/mixed-trainer.exit" && "$(cat "$prior/mixed-trainer.exit")" == 0 ]]; then
        smoke=(--smoke-run "$prior/mixed_smoke")
    fi
    rc=0
    bash "$suite/run_phase5_mixed_train.sh" --work-dir "$root/train" \
        --export-dir "$export_dir" "${smoke[@]}" || rc=$?
    printf '%s\n' "$rc" > "$root/train.exit"
    if [[ "$rc" -ne 0 ]]; then exit "$rc"; fi
    runtime_prerequisite
    run_benchmarks unified "$root/unified" --checkpoint "$export_dir"
else
    runtime_prerequisite
    run_benchmarks baseline "$root/baseline"
fi
