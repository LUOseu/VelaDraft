#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
inputs=${VELA_VIDEO_INPUTS:-/tmp/vela-video-native-input}
captures=${VELA_VIDEO_CAPTURES:-"$base/video-native-pilot"}
long=${VELA_LONG_CAPTURES:-/tmp/vela-long-capture-4090}
py=${VELA_PYTHON:-"$base/venv/bin/python"}
cd "$work/code"
mkdir -p "$work/raw"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec 9>"$base/gpu.lock"
flock 9
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv >"$work/raw/gpu.csv"
run() {
  local arm=$1
  local capture=$4
  shift
  cp "$capture" "$work/raw/$arm-capture.json"
  local rc=0
  "$py" -u research/vela_v2_selected_teacher_4090/benchmark.py \
    --config "$base/pilot_v2/config.json" --contract "$base/pilot_v2/contract.json" \
    --checkpoint "$base/assets/dflash/ckpt_final.pt" --output "$work/raw/$arm.json" --case "$@" \
    >"$work/raw/$arm.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$work/raw/$arm.exit"
  printf '%s %s\n' "$arm" "$rc"
  tail -n 5 "$work/raw/$arm.log"
}
for clip in sav 625; do
  run "$clip-32k" "$inputs/$clip-frames.npy" "$inputs/$clip-media.json" \
    "$captures/$clip-32k/capture_summary.json" --modes all selected selected all --warmup
done
for mode in all selected; do
  run "625-64k-$mode" "$long/625-512-frames.npy" "$long/625-512-media.json" \
    "$long/final-capture64-selected/capture_summary.json" --rope-chunk 32768 --modes "$mode"
done
