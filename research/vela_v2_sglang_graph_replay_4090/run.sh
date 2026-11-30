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
  --video-mme "$videos/annotations.parquet" --videos-dir "$videos/panel-clips" --video-decoder decord
  --video-id 355 --video-id 625 --video-height 448 --video-width 672 --video-frame-profile "$work/raw/profiles.json"
  --max-model-len 40960 --max-num-seqs 2 --new-tokens 64 --requests 4 --concurrency 2 --warmup 0 --repeats 1 --timeout 240)

nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv >"$work/raw/gpu.csv"
"$py" -m pytest -q -o addopts= tests/test_sglang_batched_decode_replay.py \
  --junitxml="$work/raw/cuda.xml" > "$work/raw/cuda.log" 2>&1
arms=(eager graph)
if (( $# > 1 )); then arms=("${@:2}"); fi
for arm in "${arms[@]}"; do
  policy=(--verify-width-by-visual 25000:3:1)
  if [[ "$arm" == graph ]]; then policy+=(--compact-target-graph-batches 2); fi
  rc=0
  "$py" -u research/vela_v2_sglang_video_budget_4090/video_qa.py "${common[@]}" \
    --arm borrowed --draft "$base/native-v2/sglang-draft" --visual-route attention:32:33 --visual-route-backend triton \
    --verify-decode-replay --speculative-tokens 7 "${policy[@]}" --engine-options "$work/raw/deterministic.json" \
    --output "$work/raw/$arm.json" >"$work/raw/$arm.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$work/raw/$arm.exit"
  printf '%s %s\n' "$arm" "$rc"
  if ((rc != 0)); then tail -n 24 "$work/raw/$arm.log"; exit "$rc"; fi
done
