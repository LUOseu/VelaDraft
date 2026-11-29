#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
videos=${VELA_VIDEO_ASSETS:-/tmp/vela-sglang-video-4090}
envdir=${VELA_SGLANG_ENV:-/tmp/vela-sglang-v0523}
deps=${VELA_SGLANG_VIDEO_DEPS:-/tmp/vela-sglang-video-deps}
py="$envdir/bin/python"
export CUDA_HOME=${CUDA_HOME:-/tmp/vela-sglang-cuda130-toolkit/nvidia/cu13}
export PATH="$envdir/bin:$CUDA_HOME/bin:$PATH"
cd "$work/code"
export PYTHONPATH="$PWD:$deps" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.9 FLASHINFER_CUDA_ARCH_LIST=8.9 SGLANG_DISABLE_TELEMETRY=1
export SGLANG_CACHE_DIR=${SGLANG_CACHE_DIR:-/tmp/vela-sglang-runtime-cache}
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-"$SGLANG_CACHE_DIR"}
export VELA_SGLANG_CAPTURE_ONLY=1
exec 9>"$base/gpu.lock"
flock 9
common=(--target "$base/assets/Qwen3-VL-8B-Instruct" --gpu-memory-utilization 0.65
  --arm borrowed --draft "$base/native-v2/sglang-draft" --visual-route attention:32:33 --visual-route-backend triton
  --video-mme "$videos/annotations.parquet" --videos-dir "$videos/panel-clips" --video-decoder decord
  --video-height 448 --video-width 672 --engine-options "$work/raw/deterministic.json"
  --max-model-len 40960 --max-num-seqs 2 --concurrency 2 --warmup 0 --repeats 1 --timeout 240
  --verify-decode-replay --speculative-tokens 7)
"$py" - "$work/raw/policy.json" "$work/raw/pooled-policy.json" <<'PY2'
import json
from pathlib import Path
import sys

policy = json.loads(Path(sys.argv[1]).read_text())
fit = policy["calibration"]
fit["calibration_id"] += "-pooled-only"
for obs in fit["observations"]:
    obs.update(prior_visual_mass=None, first_slot_margin=None)
with Path(sys.argv[2]).open("x") as out:
    json.dump(policy, out, indent=2, sort_keys=True, allow_nan=False)
    out.write("\n")
PY2

nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv > "$work/raw/gpu.csv"
for arm in live hybrid pooled; do
  entry=research/vela_v2_sglang_video_budget_4090/video_qa.py
  bundle="$work/raw/policy.json"
  if [[ "$arm" == live ]]; then entry=research/vela_v2_sglang_pool_ablation_4090/always_read_features.py; fi
  if [[ "$arm" == pooled ]]; then bundle="$work/raw/pooled-policy.json"; fi
  rc=0
  "$py" -u "$entry" "${common[@]}" --video-id 355 --video-id 625 --new-tokens 64 --requests 4 \
    --video-frame-profile "$work/raw/profiles.json" --verify-calibrated-policy "$bundle" \
    --output "$work/raw/$arm.json" > "$work/raw/$arm.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$work/raw/$arm.exit"
  printf '%s %s\n' "$arm" "$rc"
  if ((rc != 0)); then tail -n 24 "$work/raw/$arm.log"; exit "$rc"; fi
done
