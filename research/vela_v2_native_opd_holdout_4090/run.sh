#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
inputs=${VELA_VIDEO_INPUTS:-/tmp/vela-video-native-input}
captures=${VELA_VIDEO_CAPTURES:-"$base/video-native-pilot"}
long=${VELA_LONG_CAPTURES:-/tmp/vela-long-capture-4090}
py=${VELA_PYTHON:-"$base/venv/bin/python"}
scratch_root=${VELA_CHECKPOINT_SCRATCH:-/dev/shm}
cd "$work/code"
mkdir -p "$work/raw"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec 9>"$base/gpu.lock"
flock 9
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv > "$work/raw/gpu.csv"
cp "$work/panel/"{eval.jsonl,source-selection.json,163-source.json,355-source.json,163-media.json,355-media.json} "$work/raw/"
cp "$inputs/sav-media.json" "$work/raw/sav-media.json"

cfg="$base/pilot_v2/config.json"
contract="$base/pilot_v2/contract.json"
initial="$base/assets/dflash/ckpt_final.pt"
for size in 32 64; do
  frames="$inputs/625-frames.npy"
  media="$inputs/625-media.json"
  capture="$captures/625-32k/capture_summary.json"
  if [[ "$size" == 64 ]]; then
    frames="$long/625-512-frames.npy"
    media="$long/625-512-media.json"
    capture="$long/final-capture64-selected/capture_summary.json"
  fi
  cp "$capture" "$work/raw/train-$size-capture.json"
  cp "$media" "$work/raw/train-$size-media.json"
  "$py" - "$work/raw/train-$size.jsonl" "$size" "$frames" "$media" "$capture" <<'PY'
import json
import sys
path, size, frames, media, capture = sys.argv[1:]
with open(path, "w") as handle:
    print(json.dumps({"id": f"625-{size}k", "frames": frames, "media_metadata": media, "capture_summary": capture}), file=handle)
PY
done

evaluate() {
  local checkpoint=$1 panel=$2 out=$3 rc=0
  "$py" -u scripts/benchmark_native_video_acceptance.py --config "$cfg" --contract "$contract" \
    --checkpoint "$checkpoint" --training-panel "$panel" --video-panel "$work/panel/eval.jsonl" \
    --output "$out/eval.json" --new-tokens 32 >"$out/eval.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$out/eval.exit"
  cat "$out/eval.log"
  return "$rc"
}
mkdir "$work/raw/published"
evaluate "$initial" "$work/raw/train-32.jsonl" "$work/raw/published"

for arm in serial32 tree32 tree64; do
  mode=tree
  if [[ "$arm" == serial32 ]]; then mode=serial; fi
  size=${arm: -2}
  out="$work/raw/$arm"
  mkdir "$out"
  scratch=$(mktemp -d "$scratch_root/vela-native-holdout.XXXXXX")
  flags=(--steps 8 --time-budget-seconds 27)
  if [[ "$size" == 64 ]]; then
    flags=(--steps 2 --video-rope-chunk-rows 32768 --teacher-mlp-chunk-rows 8192)
  fi
  panel="$work/raw/train-$size.jsonl"
  rc=0
  "$py" -u -m vlm_dflash train-opd --config "$cfg" --video-panel "$panel" \
    --checkpoint "$initial" --run-dir "$scratch" --save-weights-only \
    --objective on_policy_tv --teacher-mode "$mode" --teacher-hidden-capture selected \
    --anchors 4 --branches 2 --horizon 7 "${flags[@]}" --set train.lr=0.00002 --set train.seed=42 \
    --set train.grad_accumulation_steps=1 --set train.optimizer_fused=true \
    --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner \
    >"$out/train.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$out/train.exit"
  if compgen -G "$scratch/train/*.json*" >/dev/null; then cp "$scratch"/train/*.json* "$out/"; fi
  tail -n 7 "$out/train.log"
  if ((rc == 0)); then
    "$py" research/vela_v2_native_opd_4090/audit_weights.py \
      "$scratch/train/ckpt_init.pt" "$scratch/train/ckpt_final.pt" "$out/weights.json"
    evaluate "$scratch/train/ckpt_final.pt" "$panel" "$out" || rc=$?
  fi
  rm -rf -- "$scratch"
  if ((rc != 0)); then exit "$rc"; fi
done
