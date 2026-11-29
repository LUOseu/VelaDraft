#!/usr/bin/env bash
set -euo pipefail
work=$1
heldout=$2
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
inputs=${VELA_VIDEO_INPUTS:-/tmp/vela-video-native-input}
captures=${VELA_VIDEO_CAPTURES:-"$base/video-native-pilot"}
scratch_root=${VELA_CHECKPOINT_SCRATCH:-/dev/shm}
py="$base/venv/bin/python"
panel="$work/raw/train.jsonl"
capture="$captures/625-32k/capture_summary.json"
media="$inputs/625-media.json"
frames="$inputs/625-frames.npy"
cd "$work/code"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$work/raw"
exec 9>"$base/gpu.lock"
flock 9
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv > "$work/raw/gpu.csv"
cp "$capture" "$work/raw/capture.json"
cp "$media" "$work/raw/media.json"
cp "$heldout" "$work/raw/heldout.jsonl"
"$py" - "$panel" "$frames" "$media" "$capture" <<'PY'
import json
import sys
path, frames, media, capture = sys.argv[1:]
with open(path, "x") as out:
    print(json.dumps({"id": "625-32k", "frames": frames, "media_metadata": media, "capture_summary": capture}), file=out)
PY

config="$base/pilot_v2/config.json"
contract="$base/pilot_v2/contract.json"
initial="$base/assets/dflash/ckpt_final.pt"
for arm in serial-a packed-a packed-b serial-b; do
  mode=${arm%-*}
  scratch=$(mktemp -d "$scratch_root/vela-video-borrowed.XXXXXX")
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$arm"
  rc=0
  "$py" -u research/vela_v2_video_borrowed_train_4090/profile_train.py "$work/raw/$arm.student-ms.json" \
    train-opd --config "$config" --video-panel "$panel" --checkpoint "$initial" --run-dir "$scratch" \
    --save-weights-only --steps 3 --objective on_policy_tv --teacher-mode tree --teacher-hidden-capture selected \
    --teacher-mlp-chunk-rows 8192 --anchors 4 --branches 2 --horizon 7 \
    --borrowed-visual-layers 1 17 33 --borrowed-visual-budget 1024 --borrowed-anchor-execution "$mode" \
    --set train.lr=0.00002 --set train.seed=42 --set train.grad_accumulation_steps=1 \
    --set train.optimizer_fused=true --set drafter.attention_backend=sdpa >"$work/raw/$arm.train.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$work/raw/$arm.train.exit"
  if ((rc != 0)); then tail -n 25 "$work/raw/$arm.train.log"; exit "$rc"; fi
  cp "$scratch/train/train_summary.json" "$work/raw/$arm.train.json"
  cp "$scratch/train/train_log.jsonl" "$work/raw/$arm.updates.jsonl"
  sha256sum "$scratch/train/ckpt_final.pt" > "$work/raw/$arm.weights.sha256"
  if [[ "$arm" == *-a ]]; then
    "$py" -u scripts/benchmark_native_video_acceptance.py --config "$config" --contract "$contract" \
      --checkpoint "$scratch/train/ckpt_final.pt" --training-panel "$panel" --video-panel "$heldout" \
      --output "$work/raw/$arm.eval.json" --new-tokens 32 --require-token-exact > "$work/raw/$arm.eval.log" 2>&1
  fi
  rm -- "$scratch/train/ckpt_init.pt" "$scratch/train/ckpt_final.pt"
done
