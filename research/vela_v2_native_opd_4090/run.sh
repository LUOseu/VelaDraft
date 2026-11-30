#!/usr/bin/env bash
set -euo pipefail
work=$1
shift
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
arms=("$@")
if ((${#arms[@]} == 0)); then arms=(32k-serial 32k-tree 64k-tree); fi
for arm in "${arms[@]}"; do
  case "$arm" in
    32k-serial|32k-tree|32k-chunk|64k-tree|64k-steady|64k-chunk) ;;
    *) printf 'Unknown arm %s\n' "$arm" >&2; exit 2 ;;
  esac
  size=${arm%-*}
  mode=${arm##*-}
  frames="$inputs/625-frames.npy"
  media="$inputs/625-media.json"
  capture="$captures/625-32k/capture_summary.json"
  steps=2
  rope=0
  mlp=0
  if [[ "$size" == "64k" ]]; then
    frames="$long/625-512-frames.npy"
    media="$long/625-512-media.json"
    capture="$long/final-capture64-selected/capture_summary.json"
    steps=1
    rope=32768
  fi
  if [[ "$mode" == "steady" || "$mode" == "chunk" ]]; then steps=2; fi
  if [[ "$mode" == "chunk" ]]; then mlp=8192; fi
  if [[ "$mode" == "steady" || "$mode" == "chunk" ]]; then mode=tree; fi
  out="$work/raw/$arm"
  mkdir "$out"
  cp "$capture" "$out/capture.json"
  cp "$media" "$out/media.json"
  "$py" - "$out/panel.jsonl" "$size" "$frames" "$media" "$capture" <<'PY'
import json
import sys
path, size, frames, media, capture = sys.argv[1:]
with open(path, "w") as panel:
    print(json.dumps({"id": f"625-{size}", "frames": frames, "media_metadata": media, "capture_summary": capture}), file=panel)
PY
  scratch=$(mktemp -d "$scratch_root/vela-native-opd.XXXXXX")
  rc=0
  "$py" -u -m vlm_dflash train-opd --config "$base/pilot_v2/config.json" --video-panel "$out/panel.jsonl" \
    --checkpoint "$base/assets/dflash/ckpt_final.pt" --run-dir "$scratch" --save-weights-only \
    --objective on_policy_tv --teacher-mode "$mode" --teacher-hidden-capture selected \
    --video-rope-chunk-rows "$rope" --steps "$steps" --anchors 4 --branches 2 --horizon 7 \
    --teacher-mlp-chunk-rows "$mlp" \
    --set train.lr=0.00002 --set train.seed=42 --set train.grad_accumulation_steps=1 \
    --set train.optimizer_fused=true --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner \
    > "$out/train.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$out/train.exit"
  if compgen -G "$scratch/train/*.json*" >/dev/null; then
    cp "$scratch"/train/*.json* "$out/"
  fi
  if [[ "$rc" == 0 ]]; then
    "$py" research/vela_v2_native_opd_4090/audit_weights.py \
      "$scratch/train/ckpt_init.pt" "$scratch/train/ckpt_final.pt" "$out/weights.json"
  fi
  rm -rf -- "$scratch"
  printf '%s %s\n' "$arm" "$rc"
  tail -n 4 "$out/train.log"
done
