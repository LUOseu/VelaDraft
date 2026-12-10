#!/usr/bin/env bash
# Launch a fresh guarded gate. Preserve any active Sprint 5a workload.
set -euo pipefail
root=${1:?immutable sprint root}
previous=/tmp/vela_serve_v3/phase5a
cd "$root"
test -s revision
test -s manifest.json
test -s gates/queue.sh
df -P -B1 / /home | awk 'NR>1 && $4<=12000000000 {bad=1} END {exit bad}'

find_screen() {
    { screen -ls || true; } | awk -v name="$1" '$1 ~ ("[.]" name "$") && /Attached|Detached/ {print $1}'
}

start_role() {
    local name=$1 role=$2 gpu=$3
    if [[ -z "$(find_screen "$name")" ]]; then
        VELA_PHASE5A_ROOT="$root" VELA_SPRINT5B=1 screen -dmS "$name" bash \
            "$root/source/scripts/velaserve_suite/run_campaign_queue.sh" "$role" "$gpu"
    fi
}

if [[ -z "$(find_screen vela_phase5b_publish)" && ! -e "$previous/hotfix-revision" ]]; then
    screen -dmS vela_phase5b_publish bash -c '
        set -euo pipefail
        root=$1
        prior=$2
        cd "$root"
        exec >> publish-source.log 2>&1
        while { screen -ls || true; } | grep -qE "[.]vela_phase5a_(serving|training)[[:space:]]"; do
            sleep 5
        done
        archived="$prior/source-$(cat "$prior/revision")"
        if [[ -e "$archived" || -L "$prior/source" ]]; then
            echo "Retained existing publication state for inspection."
            exit 1
        fi
        mv "$prior/source" "$archived"
        ln -s "$root/source" "$prior/source"
        cp "$root/revision" "$prior/hotfix-revision"
        printf "%s published %s to %s/source\n" "$(date -Is)" "$(cat revision)" "$prior"
    ' _ "$root" "$previous"
fi

start_role vela_phase5b_gate gate 3
start_role vela_phase5b_training training 1
start_role vela_phase5b_serving serving 0
screen -ls | grep -E 'vela_phase5[ab]'
