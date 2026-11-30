#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
inputs=${VELA_ADDITIONAL_VIDEO_INPUTS:-/tmp/vela-native-holdout.KdQ9kb/panel}
py=${VELA_PYTHON:-"$base/venv/bin/python"}
cd "$work/code"
mkdir -p "$work/raw"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec 9>"$base/gpu.lock"
flock 9
for clip in 163 355; do
  "$py" -u scripts/capture_video_features.py --config "$base/pilot_v2/config.json" \
    --contract "$base/pilot_v2/contract.json" --frames "$inputs/$clip-frames.npy" \
    --media-metadata "$inputs/$clip-media.json" --frame-count 128 \
    --question 'Describe the most important visible events in chronological order in complete sentences.' \
    --new-tokens 48 --hidden-capture selected --summary-only --out "$work/$clip" \
    >"$work/raw/$clip-capture.log" 2>&1
  cat "$work/raw/$clip-capture.log"
done
