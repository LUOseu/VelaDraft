#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
inputs=${VELA_VIDEO_INPUTS:-/tmp/vela-video-native-input}
captures=${VELA_VIDEO_CAPTURES:-"$base/video-native-pilot"}
py=${VELA_PYTHON:-"$base/venv/bin/python"}
cd "$work/code"
mkdir -p "$work/raw"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec 9>"$base/gpu.lock"
flock 9
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv >"$work/raw/gpu.csv"
cases=()
for size in 16k 32k; do
  for clip in sav 625; do
    cases+=(--case "$inputs/$clip-frames.npy" "$inputs/$clip-media.json" "$captures/$clip-$size/capture_summary.json")
    cp "$captures/$clip-$size/capture_summary.json" "$work/raw/$clip-$size-capture.json"
  done
done
rc=0
"$py" -u scripts/benchmark_video_branch_teacher.py \
  --config "$base/pilot_v2/config.json" --contract "$base/pilot_v2/contract.json" \
  --checkpoint "$base/assets/dflash/ckpt_final.pt" --output "$work/raw/results.json" \
  --anchors 4 --branches 2 --horizon 7 --seed 42 --warmup 1 --repeats 2 "${cases[@]}" \
  >"$work/raw/run.log" 2>&1 || rc=$?
printf '%s\n' "$rc" >"$work/raw/exit"
cat "$work/raw/run.log"
exit "$rc"
