#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
inputs=${VELA_VIDEO_INPUTS:-/tmp/vela-video-native-input}
extra=${VELA_ADDITIONAL_VIDEO_INPUTS:-/tmp/vela-native-holdout.KdQ9kb/panel}
captures=${VELA_VIDEO_CAPTURES:-"$base/video-native-pilot"}
py=${VELA_PYTHON:-"$base/venv/bin/python"}
scratch_root=${VELA_CHECKPOINT_SCRATCH:-/dev/shm}
cd "$work/code"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec 9>"$base/gpu.lock"
flock 9
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv >"$work/raw/gpu.csv"
"$py" - "$work" "$inputs" "$extra" "$captures" <<'PY'
import json
from pathlib import Path
import shutil
import sys
work, inputs, extra, captures = map(Path, sys.argv[1:])
cases = [
    ("sav16", inputs / "sav-frames.npy", inputs / "sav-media.json", captures / "sav-16k/capture_summary.json"),
    ("625-32", inputs / "625-frames.npy", inputs / "625-media.json", captures / "625-32k/capture_summary.json"),
]
cases += [(clip, extra / f"{clip}-frames.npy", extra / f"{clip}-media.json", work / clip / "capture_summary.json")
          for clip in ("163", "355")]
out = work / "raw"
with (out / "panel.jsonl").open("x") as handle:
    for name, frames, media, capture in cases:
        print(json.dumps({"id": name, "frames": str(frames), "media_metadata": str(media),
                          "capture_summary": str(capture)}), file=handle)
        shutil.copyfile(media, out / f"{name}-media.json")
        shutil.copyfile(capture, out / f"{name}-capture.json")
PY
for arm in off lru lookahead; do
  budget=0
  window=0
  case "$arm" in
    lru) budget=9200 ;;
    lookahead) budget=9200; window=8 ;;
  esac
  out="$work/raw/$arm"
  mkdir "$out"
  scratch=$(mktemp -d "$scratch_root/vela-prefill-multiclip.XXXXXX")
  rc=0
  "$py" -u -m vlm_dflash train-opd --config "$base/pilot_v2/config.json" --video-panel "$work/raw/panel.jsonl" \
    --checkpoint "$base/assets/dflash/ckpt_final.pt" --run-dir "$scratch" --save-weights-only \
    --objective on_policy_tv --teacher-mode tree --teacher-hidden-capture selected \
    --anchors 4 --branches 2 --horizon 7 --steps 12 --teacher-prefill-cache-mib "$budget" \
    --teacher-prefill-cache-lookahead "$window" --set train.lr=0.00002 --set train.seed=42 \
    --set train.grad_accumulation_steps=1 --set train.optimizer_fused=true \
    --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner >"$out/train.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$out/train.exit"
  if compgen -G "$scratch/train/*.json*" >/dev/null; then cp "$scratch"/train/*.json* "$out/"; fi
  if ((rc == 0)); then
    "$py" research/vela_v2_native_opd_4090/audit_weights.py \
      "$scratch/train/ckpt_init.pt" "$scratch/train/ckpt_final.pt" "$out/weights.json"
  fi
  rm -rf -- "$scratch"
  printf '%s %s\n' "$arm" "$rc"
  tail -n 5 "$out/train.log"
  if ((rc != 0)); then exit "$rc"; fi
done
