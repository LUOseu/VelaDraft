#!/usr/bin/env bash
# Replace only this project's Phase 3+4 waiters when all cards are occupied by other users.
set -euo pipefail
root=${1:-/tmp/vela_serve_v3/phase5a}
cd "$root"
for path in revision manifest.json gates/queue.sh source/scripts/velaserve_suite/run_suite.py \
            source/scripts/velaserve_suite/run_phase5_mixed_train.sh; do
    test -s "$path"
done
df -P -B1 / /home | awk 'NR>1 && $4<=12000000000 {bad=1} END {exit bad}'

old_job_started() {
    local log
    for log in /tmp/vela_serve_v3/phase34/queue-serving.log /tmp/vela_serve_v3/phase34/queue-mixed.log; do
        if [[ -f "$log" ]] && grep -q 'acquired GPU' "$log"; then
            return 0
        fi
    done
    return 1
}

all_busy_foreign() {
    local gpu used pids pid owner me found
    me=$(id -u)
    for gpu in 0 1 2 3; do
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
        [[ "$used" =~ ^[0-9]+$ && "$used" -ge 500 ]] || return 1
        pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
        found=0
        while read -r pid; do
            [[ "$pid" =~ ^[0-9]+$ ]] || continue
            owner=$(ps -o uid= -p "$pid" | tr -d ' ') || return 1
            [[ "$owner" =~ ^[0-9]+$ && "$owner" != "$me" ]] || return 1
            found=1
        done <<< "$pids"
        [[ "$found" == 1 ]] || return 1
    done
}

find_screen() {
    { screen -ls || true; } | awk -v name="$1" '$1 ~ ("[.]" name "$") && /Attached|Detached/ {print $1}'
}

if ! old_job_started && all_busy_foreign; then
    for name in vela_phase34_serving vela_phase34_mixed; do
        if old_job_started || ! all_busy_foreign; then
            break
        fi
        earlier=$(find_screen "$name")
        if [[ -n "$earlier" ]]; then
            [[ "$earlier" =~ ^[0-9]+\.$name$ ]] || exit 3
            screen -S "$earlier" -X quit
            printf '%s replaced project waiter %s\n' "$(date -Is)" "$earlier"
        fi
    done
fi

start_queue() {
    local name=$1 role=$2 gpu=$3
    if [[ -z "$(find_screen "$name")" ]]; then
        VELA_PHASE5A_ROOT="$root" screen -dmS "$name" bash \
            "$root/source/scripts/velaserve_suite/run_campaign_queue.sh" "$role" "$gpu"
    fi
}
start_queue vela_phase5a_serving serving 0
start_queue vela_phase5a_training training 1
screen -ls | grep -E 'vela_phase34|vela_phase5a'
