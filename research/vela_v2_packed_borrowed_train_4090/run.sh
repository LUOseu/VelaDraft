#!/usr/bin/env bash
set -euo pipefail
work=$1
scratch=$2
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
py="$base/venv/bin/python"
prepared="$base/pilot_v2"
initial="$base/assets/dflash/ckpt_final.pt"
cd "$work/code"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$work/raw"
exec 9>"$base/gpu.lock"
flock 9
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv > "$work/raw/gpu.csv"
"$py" -c 'import platform, torch, transformers; print(platform.platform(), torch.__version__, transformers.__version__)' > "$work/raw/versions.txt"

for arm in serial-a packed-a packed-b serial-b; do
  mode=${arm%-*}
  checkpoint="$scratch/$arm"
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$arm"
  TIMEFORMAT=%R
  { time "$py" -m vlm_dflash.cli train-opd --config "$prepared/config.json" \
    --dataset-run "$prepared" --checkpoint "$initial" --run-dir "$checkpoint" \
    --steps 48 --save-weights-only --objective on_policy_tv --anchors 4 --branches 2 --horizon 7 --teacher-mode tree \
    --borrowed-visual-layers 1 17 33 --borrowed-visual-budget 128 --borrowed-anchor-execution "$mode" \
    --set train.lr=0.00002 --set train.seed=42 --set train.optimizer_fused=true \
    --set train.grad_accumulation_steps=1 --set drafter.attention_backend=sdpa \
    > "$work/raw/$arm.train.log" 2>&1; } 2> "$work/raw/$arm.wall"
  cp "$checkpoint/config.json" "$work/raw/$arm.config.json"
  cp "$checkpoint/train/train_summary.json" "$work/raw/$arm.train.json"
  cp "$checkpoint/train/train_log.jsonl" "$work/raw/$arm.updates.jsonl"
  sha256sum "$checkpoint/train/ckpt_final.pt" > "$work/raw/$arm.weights.sha256"
  if [[ "$arm" == *-a ]]; then
    "$py" scripts/benchmark_shared_visual_generate.py --config "$prepared/config.json" --dataset-run "$prepared" \
      --checkpoint "$checkpoint/train/ckpt_final.pt" --output "$work/raw/$arm.rollout.json" \
      --limit 16 --new-tokens 32 --visual-limit 128 --target-layer-ids 1 17 33 --warmup 0 --repeats 1 \
      --arms borrowed_kv > "$work/raw/$arm.eval.log" 2>&1
  fi
  rm -- "$checkpoint/train/ckpt_init.pt" "$checkpoint/train/ckpt_final.pt"
done
