#!/usr/bin/env bash
# Preserve live benchmark arms while moving their dispatchers to the primary policy.
set -euo pipefail
root=${1:?phase 6 directory}
gpu=${2:?physical GPU}
old=${3:?previous worker PID, or 0}
source="$root/source"
ssd=/tmp/vela-g0-ssd-20261130.q9cdF7
python=/home/lyh/vela-g0-scale-20261130/g1-sglang-0523/venv/bin/python
cd "$root"
exec >>"primary-worker-$gpu.log" 2>&1
test -s primary-checkpoint.json
test -s primary-revision
exec 9>"${root%/*}/.sprint5a-gpu-$gpu.lock"
flock 9
if [[ "$old" != 0 && -r "/proc/$old/cmdline" ]]; then
    mapfile -d '' -t args < "/proc/$old/cmdline"
    [[ " ${args[*]} " == *" $source/scripts/velaserve_suite/phase6_pool.py --root $root --source $source --gpu $gpu "* ]]
    kill -TERM "$old"
fi
flock -u 9
exec 9>&-
printf '%s primary worker ready on GPU %s\n' "$(date -Is)" "$gpu"

export PYTHONPATH="$source:$root/gates" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_HOME="$ssd/g1-cuda-components-13.0/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.6 FLASHINFER_CUDA_ARCH_LIST=8.6
export TRITON_CACHE_DIR="$ssd/g1-native/triton" XDG_CACHE_HOME="$ssd/g1-native/xdg-cache"
export FLASHINFER_WORKSPACE_BASE="$ssd/g1-native/flashinfer" VLLM_CACHE_ROOT=/tmp/vllm-cache
exec "$python" "$source/scripts/velaserve_suite/phase6_pool.py" --root "$root" --source "$source" \
    --gpu "$gpu" --release "$root/primary-checkpoint.json" --primary
