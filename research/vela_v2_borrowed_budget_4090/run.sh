#!/usr/bin/env bash
set -euo pipefail
work=$1
checkpoints=$2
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

# Verify image disjointness against the actual regenerated inputs as well as
# the prepared training split checked by the rollout harness.
"$py" - "$prepared" > "$work/raw/data-audit.json" <<'PY'
import json
import sys
from functools import cache
from pathlib import Path

from scripts.benchmark_shared_visual_generate import heldout_panel
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_paths
from vlm_dflash.utils import sha256_file

prepared = Path(sys.argv[1])
panel, _, provenance = heldout_panel(prepared, 16)
regen = prepared / 'regen' / 'target_data.jsonl'
rows, media = load_sharegpt(regen, meta_path=prepared / 'data' / 'meta.json')
digest = cache(sha256_file)
train_hashes = {digest(path.resolve()) for row in rows for path in row_image_paths(row, media)}
eval_hashes = {image['sha256'] for _, images in panel for image in images}
overlap = train_hashes & eval_hashes
if overlap:
    raise ValueError('Regenerated training and evaluation share image bytes.')
print(json.dumps({**provenance, 'regenerated_rows': len(rows), 'regenerated_image_count': len(train_hashes),
                  'regenerated_json_sha256': digest(regen), 'regenerated_validation_image_overlap': len(overlap)}, indent=2))
PY

rollout() {
  local arm=$1 weights=$2
  shift 2
  "$py" scripts/benchmark_shared_visual_generate.py --config "$prepared/config.json" \
    --dataset-run "$prepared" --checkpoint "$weights" --output "$work/raw/$arm.rollout.json" \
    --limit 16 --new-tokens 32 --visual-limit 128 --target-layer-ids 1 17 33 --warmup 0 --repeats 1 \
    --arms "$@" > "$work/raw/$arm.eval.log" 2>&1
}

printf '%s %s\n' "$(date --iso-8601=seconds)" baseline
rollout baseline "$initial" projected_kv projected_budget borrowed_kv
for pair in 42:off 42:on 43:on 43:off; do
  seed=${pair%:*}
  mode=${pair#*:}
  arm="$mode-$seed"
  run_dir="$checkpoints/$arm"
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$arm"
  TIMEFORMAT=%R
  { time "$py" -m vlm_dflash.cli train-opd --config "$prepared/config.json" \
    --dataset-run "$prepared" --checkpoint "$initial" --run-dir "$run_dir" \
    --steps 256 --time-budget-seconds 24 --save-weights-only --objective "${mode}_policy_tv" \
    --anchors 4 --branches 2 --horizon 7 --teacher-mode tree \
    --borrowed-visual-layers 1 17 33 --borrowed-visual-budget 128 \
    --set train.lr=0.00002 --set train.seed="$seed" --set train.optimizer_fused=true \
    --set train.grad_accumulation_steps=1 --set drafter.attention_backend=sdpa \
    > "$work/raw/$arm.train.log" 2>&1; } 2> "$work/raw/$arm.train.wall"
  cp "$run_dir/config.json" "$work/raw/$arm.config.json"
  cp "$run_dir/train/train_summary.json" "$work/raw/$arm.train.json"
  cp "$run_dir/train/train_log.jsonl" "$work/raw/$arm.updates.jsonl"
  rollout "$arm" "$run_dir/train/ckpt_final.pt" borrowed_kv
  rm -- "$run_dir/train/ckpt_init.pt" "$run_dir/train/ckpt_final.pt"
done
