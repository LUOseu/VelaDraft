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
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv >"$work/raw/gpu.csv"
"$py" - "$work/raw" "$inputs" "$captures" "$long" <<'PY'
import json
from pathlib import Path
import shutil
import sys
out, inputs, captures, long = map(Path, sys.argv[1:])
cases = [
    ("mixed", "sav16", inputs / "sav-frames.npy", inputs / "sav-media.json",
     captures / "sav-16k/capture_summary.json"),
    ("mixed", "625-32", inputs / "625-frames.npy", inputs / "625-media.json",
     captures / "625-32k/capture_summary.json"),
    ("long", "625-64", long / "625-512-frames.npy", long / "625-512-media.json",
     long / "final-capture64-selected/capture_summary.json"),
]
for panel, name, frames, media, capture in cases:
    with (out / f"{panel}.jsonl").open("a") as f:
        print(json.dumps({"id": name, "frames": str(frames), "media_metadata": str(media),
                          "capture_summary": str(capture)}), file=f)
    shutil.copyfile(capture, out / f"{name}-capture.json")
    shutil.copyfile(media, out / f"{name}-media.json")
PY
for arm in mixed-base mixed-cache long-base long-cache; do
  panel=${arm%-*}
  out="$work/raw/$arm"
  mkdir "$out"
  cache_mib=0
  if [[ "$panel" == "mixed" ]]; then
    flags=(--steps 4)
    if [[ "$arm" == *-cache ]]; then cache_mib=11000; fi
  else
    flags=(--steps 2 --video-rope-chunk-rows 32768 --teacher-mlp-chunk-rows 8192)
    if [[ "$arm" == *-cache ]]; then cache_mib=13000; fi
  fi
  scratch=$(mktemp -d "$scratch_root/vela-teacher-prefill.XXXXXX")
  rc=0
  "$py" -u -m vlm_dflash train-opd --config "$base/pilot_v2/config.json" --video-panel "$work/raw/$panel.jsonl" \
    --checkpoint "$base/assets/dflash/ckpt_final.pt" --run-dir "$scratch" --save-weights-only \
    --objective on_policy_tv --teacher-mode tree --teacher-hidden-capture selected \
    --anchors 4 --branches 2 --horizon 7 --teacher-prefill-cache-mib "$cache_mib" "${flags[@]}" \
    --set train.lr=0.00002 --set train.seed=42 --set train.grad_accumulation_steps=1 --set train.optimizer_fused=true \
    --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner >"$out/train.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$out/train.exit"
  if compgen -G "$scratch/train/*.json*" >/dev/null; then cp "$scratch"/train/*.json* "$out/"; fi
  if ((rc == 0)); then
    "$py" research/vela_v2_native_opd_4090/audit_weights.py \
      "$scratch/train/ckpt_init.pt" "$scratch/train/ckpt_final.pt" "$out/weights.json"
  fi
  rm -rf -- "$scratch"
  printf '%s %s\n' "$arm" "$rc"
  tail -n 6 "$out/train.log"
  if ((rc != 0)); then exit "$rc"; fi
done
