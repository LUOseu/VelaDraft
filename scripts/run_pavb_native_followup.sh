#!/usr/bin/env bash
# Run from the repository on the A6000 after the frozen joint G0 arm has finished.
set -euo pipefail
run=${1:?experiment root required}
fast=${2:?SSD asset root required}
export CUDA_VISIBLE_DEVICES=${3:?assigned GPU UUID required}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_HOME="$fast/g1-cuda-components-13.0/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.6 FLASHINFER_CUDA_ARCH_LIST=8.6
export TRITON_CACHE_DIR="$fast/g1-native/triton" XDG_CACHE_HOME="$fast/g1-native/xdg-cache"
export FLASHINFER_WORKSPACE_BASE="$fast/g1-native/flashinfer"

out="$run/g1-adapted-followup"
mkdir -p "$out"
joint="$run/formal-g0/distilled_cross_head"
draft="$out/pavb-draft"
target="$fast/target8b"
sg="$run/g1-sglang-0523/venv/bin/python"
if [[ ! -s "$draft/bridge.json" ]]; then
    "$fast/venv/bin/python" -m vlm_dflash export "$joint" --out-dir "$out/export"
    "$fast/venv/bin/python" scripts/export_sglang_draft.py --export "$out/export" --out "$draft" \
        --target "$target" --visual-layer-ids 24,28,33 > "$out/export-receipt.json"
fi

failed=0
benchmark() {
    local name=$1
    shift
    if [[ -s "$out/$name.json" ]] &&
        "$fast/venv/bin/python" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "complete")' "$out/$name.json"; then
        return
    fi
    if [[ -e "$out/$name.json" ]]; then
        mv "$out/$name.json" "$out/$name.incomplete.$(date -u +%s).json"
    fi
    local status=0
    "$sg" scripts/benchmark_native_visual_sglang.py --target "$target" "$@" --output "$out/$name.json" \
        > "$out/$name.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$out/$name.exit"
    if ((status != 0)); then
        echo "$name exited with status $status" >&2
        failed=1
    fi
}

route=page-summary:32:33:64:8:-1:interval
video=(--video-mme "$run/g1-videomme/annotations.parquet" --videos-dir "$run/g1-videomme/videos"
    --video-id 355 --video-id 625 --video-description --video-frames 256 --video-decoder decord
    --max-num-seqs 2 --gpu-memory-utilization 0.68 --new-tokens 128 --requests 4 --concurrency 1 2
    --repeats 1 --warmup 2 --timeout 240)
proposal=(--arm borrowed --proposal-graph-batches 1 2
    --proposal-graph-text 2048 --proposal-graph-visual 1216)
video_engine="$run/g1-native-cuda13-results/engine.json"
if [[ ${4:-} == match-video-pool ]]; then
    "$fast/venv/bin/python" - "$out" "$video_engine" <<'PY'
from pathlib import Path
import sys
from vlm_dflash.utils import read_json, write_json

out, engine = map(Path, sys.argv[1:])
reports = [read_json(out / f"video-{arm}.json") for arm in ("stride", "interval")]
if any(report["status"] != "complete" for report in reports):
    raise SystemExit("Both adapted video reports must be complete.")
slots = [report["cases"][-1]["server_info_after"]["max_total_num_tokens"] for report in reports]
opts = read_json(engine)
opts["max_total_tokens"] = slots[1]
write_json(out / "engine-video-matched-pool.json", opts)
PY
    benchmark video-stride-matched-pool "${video[@]}" "${proposal[@]}" --draft "$draft" \
        --engine-options "$out/engine-video-matched-pool.json" --visual-route stride:32
    "$fast/venv/bin/python" scripts/summarize_pavb_native_followup.py "$out"
    exit "$failed"
fi
video+=(--engine-options "$video_engine")
legacy="$fast/g1-native/sglang-draft"
benchmark video-legacy-stride "${video[@]}" "${proposal[@]}" --draft "$legacy" --visual-route stride:32
benchmark video-legacy-interval "${video[@]}" "${proposal[@]}" --draft "$legacy" --visual-route "$route"
benchmark video-stride "${video[@]}" "${proposal[@]}" --draft "$draft" --visual-route stride:32
benchmark video-interval "${video[@]}" "${proposal[@]}" --draft "$draft" --visual-route "$route"

inputs="$run/g1-concurrency-inputs"
images=(--source "$inputs/source.jsonl" --images-dir "$inputs/media" --limit 64
    --requests 64 --concurrency 32 64 --warmup 8 --repeats 1 --new-tokens 128 --ignore-eos
    --gpu-memory-utilization 0.72 --min-pixels 65536 --max-pixels 1048576)
graph=(--engine-options "$inputs/engine-graph64.json" --target-graph)
benchmark image-ar "${images[@]}" "${graph[@]}" --arm ar
benchmark image-projected "${images[@]}" "${graph[@]}" --arm projected --draft "$fast/g1-native/sglang-draft"
# A 224-row experimental budget assigns half the requests width 4 at a physical batch of 64.
benchmark image-roofline "${images[@]}" --engine-options "$inputs/engine.json" --arm borrowed --draft "$draft" \
    --visual-route "$route" --verify-roofline-ridge-rows 224 --verify-roofline-visual-entropy \
    --compact-target-graph-batches 16 24 32 40 48 56 64 --text-kv-pool-tokens 16384
"$fast/venv/bin/python" scripts/summarize_pavb_native_followup.py "$out"
exit "$failed"
