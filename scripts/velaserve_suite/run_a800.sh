#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
root=$(dirname "$repo")
export PATH="/root/autodl-tmp/envs/vela/bin:$PATH"
mkdir -p "$root"/{tmp,cache,results}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export HF_HOME="$root/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="$root/cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor"
export FLASHINFER_WORKSPACE_BASE="$root/cache/flashinfer" VLLM_CACHE_ROOT="$root/cache/vllm"
export VLLM_PLUGINS=""
export TORCH_EXTENSIONS_DIR="$root/cache/torch-extensions" CUDA_CACHE_PATH="$root/cache/cuda"
export SGLANG_CACHE_DIR="$root/cache/sglang" SGLANG_JIT_CACHE_DIR="$root/cache/sglang-jit"
export TORCH_CUDA_ARCH_LIST=8.0 FLASHINFER_CUDA_ARCH_LIST=8.0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false MAX_JOBS=4
cd "$repo"
if [[ -r "$root/cuda-toolchain.sh" ]]; then
    source "$root/cuda-toolchain.sh"
fi
case " $* " in
    *" --plan-only "*) exec /root/autodl-tmp/envs/vela/bin/python -m scripts.velaserve_suite.a800 "$@" ;;
esac
exec >>"$root/results/launcher.log" 2>&1
exec /root/autodl-tmp/envs/vela/bin/python -m scripts.velaserve_suite.a800 "$@"
