#!/usr/bin/env bash
set -euo pipefail
work=$1
shift
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
videos=${VELA_VIDEO_ASSETS:-/tmp/vela-sglang-video-4090}
envdir=${VELA_SGLANG_ENV:-/tmp/vela-sglang-v0523}
deps=${VELA_SGLANG_VIDEO_DEPS:-/tmp/vela-sglang-video-deps}
py="$envdir/bin/python"
export CUDA_HOME=${CUDA_HOME:-/tmp/vela-sglang-cuda130-toolkit/nvidia/cu13}
export PATH="$envdir/bin:$CUDA_HOME/bin:$PATH"
cd "$work/code-guard"
export PYTHONPATH="$PWD:$deps" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.9 FLASHINFER_CUDA_ARCH_LIST=8.9 SGLANG_DISABLE_TELEMETRY=1
export SGLANG_CACHE_DIR=${SGLANG_CACHE_DIR:-/tmp/vela-sglang-runtime-cache}
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-"$SGLANG_CACHE_DIR"}
export VELA_SGLANG_CAPTURE_ONLY=1
exec 9>"$base/gpu.lock"
flock 9
common=(--target "$base/assets/Qwen3-VL-8B-Instruct" --gpu-memory-utilization 0.65
  --video-mme "$videos/annotations.parquet" --videos-dir "$videos/panel-clips" --video-decoder decord
  --video-id 355 --video-id 625 --video-height 448 --video-width 672 --video-frame-profile "$work/raw/profiles.json"
  --max-model-len 40960 --max-num-seqs 2 --new-tokens 64 --requests 4 --concurrency 2 --warmup 0 --repeats 1 --timeout 240)


rc=0
"$py" -u research/vela_v2_sglang_video_budget_4090/video_qa.py "${common[@]}" \
  --arm borrowed --draft "$base/native-v2/sglang-draft" --visual-route attention:32:33 --visual-route-backend triton \
  --verify-calibrated-policy "$work/raw/legacy-policy.json" --compact-target-graph-batches 2 \
  --engine-options "$work/raw/deterministic.json" --output "$work/raw/profile-mismatch.json" \
  >"$work/raw/profile-mismatch.log" 2>&1 || rc=$?
printf '%s\n' "$rc" >"$work/raw/profile-mismatch.exit"
tail -n 10 "$work/raw/profile-mismatch.log"
if ((rc == 0)) || ! grep -q 'Native verification policy configuration differs at: enable_deterministic_inference' "$work/raw/profile-mismatch.log"; then
  exit 1
fi
