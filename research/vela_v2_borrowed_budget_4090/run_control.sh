#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
prepared="$base/pilot_v2"
py="$base/venv/bin/python"
cd "$work/code"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$work/raw"
exec 9>"$base/gpu.lock"
flock 9
"$py" scripts/benchmark_shared_visual_generate.py --config "$prepared/config.json" \
  --dataset-run "$prepared" --checkpoint "$base/assets/dflash/ckpt_final.pt" \
  --output "$work/raw/representation-control.rollout.json" \
  --limit 16 --new-tokens 32 --visual-limit 128 --target-layer-ids 1 17 33 --warmup 0 --repeats 1 \
  --draft-attention-backend sdpa \
  --arms projected_budget borrowed_sdpa borrowed_kv > "$work/raw/representation-control.eval.log" 2>&1
