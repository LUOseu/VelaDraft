#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
py="$base/venv/bin/python"
cd "$work/code"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-"$work/inductor-cache"}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-"$work/triton-cache"}
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$work/raw"
exec 9>"$base/gpu.lock"
flock 9
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,power.limit --format=csv > "$work/raw/gpu.csv"
"$py" -c 'import platform, torch, triton, transformers; print(platform.platform()); print(torch.__version__, torch.version.cuda, triton.__version__, transformers.__version__)' > "$work/raw/versions.txt"

for arm in one-a sixteen-a sixteen-b one-b; do
  slots=1
  if [[ "$arm" == sixteen-* ]]; then slots=16; fi
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$arm"
  rc=0
  TIMEFORMAT=%R
  { time "$py" -c '
import resource
import runpy
import sys

sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
print("process_peak_rss_kib", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
' scripts/benchmark_v2_training.py \
    --config "$base/pilot_v2/config.json" --features "$base/pilot_v2/features" \
    --contract "$base/pilot_v2/contract.json" --checkpoint "$base/assets/dflash/ckpt_final.pt" \
    --out "$work/raw/$arm" --seed 42 --warmup 2 --updates 8 --profile-optimizer \
    --set train.micro_batch_size=8 --set train.grad_accumulation_steps=8 \
    --set train.optimizer_fused=true --set train.offline_feature_mmap=true \
    --set train.offline_feature_mmap_cache_shards="$slots" \
    --set train.num_workers=0 --set train.pin_memory=false --set train.non_blocking=false \
    --set train.defer_step_metrics=true --set train.compile_draft_layers=true \
    --set drafter.attention_backend=flex_attention --set drafter.anchor_layout=compact \
    --set drafter.ce_backward=inplace --set drafter.ce_chunk_size=512 \
    > "$work/raw/$arm.log" 2>&1; } 2> "$work/raw/$arm.wall" || rc=$?
  printf '%s\n' "$rc" > "$work/raw/$arm.exit"
  if ((rc != 0)); then
    tail -n 35 "$work/raw/$arm.log" >&2
    exit "$rc"
  fi
done
