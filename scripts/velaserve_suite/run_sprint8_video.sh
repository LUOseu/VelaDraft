#!/usr/bin/env bash
set -euo pipefail

root=${1:-/tmp/vela_serve_v3/phase8}
ssd=/tmp/vela-g0-ssd-20261130.q9cdF7
sg=/home/lyh/vela-g0-scale-20261130/g1-sglang-0523/venv/bin/python
source_dir="$root/source"

exec >>"$root/video-launcher.log" 2>&1
cd "$source_dir"
exec 7>"$root/../.sprint8-isolated.lock"
flock 7
export PYTHONPATH="$source_dir:$root/gates" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_HOME="$ssd/g1-cuda-components-13.0/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.6 FLASHINFER_CUDA_ARCH_LIST=8.6
export TRITON_CACHE_DIR="$ssd/g1-native/triton" XDG_CACHE_HOME="$ssd/g1-native/xdg-cache"
export FLASHINFER_WORKSPACE_BASE="$ssd/g1-native/flashinfer" VLLM_CACHE_ROOT=/tmp/vllm-cache

exec "$sg" -m scripts.velaserve_suite.sprint8 --root "$root" --source "$source_dir"
