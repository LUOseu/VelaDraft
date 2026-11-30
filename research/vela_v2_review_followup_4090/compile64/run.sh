#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
py="$base/venv/bin/python"
cd "$work/code"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$work/inductor-cache" TRITON_CACHE_DIR="$work/triton-cache"
export TORCH_LOGS=recompiles
mkdir -p "$work/raw"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,power.limit --format=csv > "$work/raw/gpu.csv"
"$py" -c 'import platform, torch, triton, transformers; print(platform.platform()); print(torch.__version__, torch.version.cuda, triton.__version__, transformers.__version__)' > "$work/raw/versions.txt"
for arm in eager-a compile-first compile-repeat eager-b; do
  compile=false
  if [[ "$arm" == compile-* ]]; then compile=true; fi
  du -sb "$work/inductor-cache" "$work/triton-cache" 2>/dev/null > "$work/raw/$arm.cache-before" || true
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$arm"
  rc=0
  TIMEFORMAT=%R
  { time "$py" scripts/benchmark_v2_training.py \
    --config "$base/pilot_v2/config.json" --features "$base/pilot_v2/features" \
    --contract "$base/pilot_v2/contract.json" --checkpoint "$base/assets/dflash/ckpt_final.pt" \
    --out "$work/raw/$arm" --seed 42 --warmup 4 --updates 12 --profile-optimizer \
    --set train.micro_batch_size=8 --set train.grad_accumulation_steps=8 \
    --set train.optimizer_fused=true --set train.offline_feature_mmap=true \
    --set train.num_workers=0 --set train.pin_memory=false --set train.non_blocking=false \
    --set train.defer_step_metrics=true --set train.compile_draft_layers="$compile" \
    --set drafter.attention_backend=flex_attention --set drafter.anchor_layout=compact \
    --set drafter.ce_backward=inplace --set drafter.ce_chunk_size=512 \
    > "$work/raw/$arm.log" 2>&1; } 2> "$work/raw/$arm.wall" || rc=$?
  printf '%s\n' "$rc" > "$work/raw/$arm.exit"
  if ((rc != 0)); then
    tail -n 35 "$work/raw/$arm.log" >&2
    exit "$rc"
  fi
done
du -sb "$work/inductor-cache" "$work/triton-cache" > "$work/raw/final.cache-after"
