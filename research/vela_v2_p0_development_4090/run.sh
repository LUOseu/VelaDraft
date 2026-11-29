#!/usr/bin/env bash
set -euo pipefail
work=$1
scratch=$2
stage=${3:-all}
case "$stage" in
  all) arms=(projected borrowed) ;;
  borrowed) arms=(borrowed) ;;
  *) printf 'Unsupported stage: %s\n' "$stage" >&2; exit 2 ;;
esac
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
py="$base/venv/bin/python"
prepared="$base/pilot_v2"
config="$prepared/config.json"
initial="$scratch/shared-init.pt"
cd "$work/code"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$work/raw"
exec 9>"$base/gpu.lock"
flock 9
if [[ "$stage" == all ]]; then
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv > "$work/raw/gpu.csv"
  "$py" -c 'import platform, torch, transformers; print(platform.platform(), torch.__version__, transformers.__version__)' > "$work/raw/versions.txt"
  "$py" scripts/init_dflash_reference.py --config "$config" --seed 42 --set drafter.attention_backend=sdpa \
    --output "$initial" >"$work/raw/init.log" 2>&1
  sha256sum "$initial" > "$work/raw/init.sha256"
else
  test -s "$work/raw/projected.rollout.json"
  sha256sum --check "$work/raw/init.sha256"
fi
for arm in "${arms[@]}"; do
  flags=(--projected-visual-budget 128)
  eval_arm=projected_budget
  if [[ "$arm" == borrowed ]]; then
    flags=(--borrowed-visual-budget 128 --borrowed-visual-layers 24 28 33 --borrowed-anchor-execution packed)
    eval_arm=borrowed_kv
  fi
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$arm"
  dir="$scratch/$arm"
  rc=0
  "$py" -u -m vlm_dflash train-opd --config "$config" --dataset-run "$prepared" --checkpoint "$initial" \
    --run-dir "$dir" --save-weights-only --steps 1024 --objective reference_ce --teacher-hidden-capture selected \
    --anchors 4 --set train.lr=0.0002 --set train.seed=42 --set train.optimizer_fused=true \
    --set train.grad_accumulation_steps=1 --set drafter.attention_backend=sdpa "${flags[@]}" \
    > "$work/raw/$arm.train.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$work/raw/$arm.train.exit"
  if ((rc)); then tail -n 25 "$work/raw/$arm.train.log"; exit "$rc"; fi
  cp "$dir/train/train_summary.json" "$work/raw/$arm.train.json"
  cp "$dir/train/train_log.jsonl" "$work/raw/$arm.updates.jsonl"
  sha256sum "$dir/train/ckpt_final.pt" > "$work/raw/$arm.weights.sha256"
  rollout=(--config "$config" --dataset-run "$prepared" --checkpoint "$dir/train/ckpt_final.pt"
    --limit 16 --new-tokens 64 --visual-limit 128 --target-layer-ids 24 28 33
    --draft-attention-backend sdpa --warmup 0 --repeats 1)
  "$py" -u scripts/benchmark_shared_visual_generate.py "${rollout[@]}" --arms "$eval_arm" \
    --output "$work/raw/$arm.rollout.json" > "$work/raw/$arm.rollout.log" 2>&1
  if [[ "$arm" == borrowed ]]; then
    "$py" -u scripts/benchmark_shared_visual_generate.py "${rollout[@]}" --arms borrowed_sdpa \
      --output "$work/raw/borrowed.sdpa.rollout.json" > "$work/raw/borrowed.sdpa.rollout.log" 2>&1
  fi
  rm -- "$dir/train/ckpt_init.pt" "$dir/train/ckpt_final.pt"
done
