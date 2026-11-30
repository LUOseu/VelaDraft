#!/usr/bin/env bash
set -euo pipefail
work=$1
mode=${2:-all}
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

if [[ "$mode" == all ]]; then
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv > "$work/raw/gpu.csv"
  "$py" -u scripts/calibrate_borrowed_visual_layers.py --config "$prepared/config.json" \
    --dataset-run "$prepared" --checkpoint "$initial" --visual-limit 128 --images-per-stage 12 \
    --anchors-per-image 3 --shortlist 4 --seed 42 --target-layer-ids 1 17 33 \
    --output "$work/raw/calibration.json" > "$work/raw/calibration.log" 2>&1
elif [[ "$mode" != evaluate ]]; then
  exit 2
fi

mapping=$("$py" - "$work/raw/calibration.json" <<'PY'
import json
import sys

from scripts.calibrate_borrowed_visual_layers import rank_mappings

with open(sys.argv[1]) as fh:
    calibration = json.load(fh)
stage = calibration['selection']
baseline = tuple(calibration['baseline'])
ranked = rank_mappings(list(map(tuple, stage['mappings'])), stage['survival_counts'], baseline)
assert list(ranked[0]) == calibration['selected']
print(*next(mapping for mapping in ranked if mapping != baseline))
PY
)
read -r -a candidate <<< "$mapping"
"$py" scripts/benchmark_shared_visual_generate.py --config "$prepared/config.json" \
  --dataset-run "$prepared" --checkpoint "$initial" --output "$work/raw/holdout.json" \
  --limit 16 --new-tokens 32 --visual-limit 128 --target-layer-ids 1 17 33 \
  --compare-target-layer-ids "${candidate[@]}" --warmup 0 --repeats 1 \
  --arms projected_budget borrowed_kv borrowed_candidate > "$work/raw/holdout.log" 2>&1
