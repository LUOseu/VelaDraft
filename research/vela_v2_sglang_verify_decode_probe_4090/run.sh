#!/usr/bin/env bash
set -euo pipefail
work=$1
shift
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
videos=${VELA_VIDEO_ASSETS:-/tmp/vela-sglang-video-4090}
envdir=${VELA_SGLANG_ENV:-/tmp/vela-sglang-v0523}
deps=${VELA_SGLANG_VIDEO_DEPS:-/tmp/vela-sglang-video-deps}
py="$envdir/bin/python"
export CUDA_HOME=${CUDA_HOME:-/tmp/vela-sglang-cuda130-toolkit/nvidia/cu13}
export PATH="$envdir/bin:$CUDA_HOME/bin:$PATH"
cd "$work/code"
export PYTHONPATH="$PWD:$deps" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.9 FLASHINFER_CUDA_ARCH_LIST=8.9 SGLANG_DISABLE_TELEMETRY=1
export SGLANG_CACHE_DIR=${SGLANG_CACHE_DIR:-/tmp/vela-sglang-runtime-cache}
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-"$SGLANG_CACHE_DIR"}
export VELA_SGLANG_CAPTURE_ONLY=1
exec 9>"$base/gpu.lock"
flock 9
common=(--target "$base/assets/Qwen3-VL-8B-Instruct" --gpu-memory-utilization 0.65
  --video-mme "$videos/annotations.parquet" --videos-dir "$videos/panel-clips" --video-decoder decord
  --video-id 355 --video-id 625 --video-height 448 --video-width 672 --video-frame-profile "$work/raw/profiles.json"
  --max-model-len 40960 --max-num-seqs 2 --new-tokens 64 --requests 4 --concurrency 2 --warmup 0 --repeats 1 --timeout 240)



"$py" - "$work" <<'PY2'
import json
from pathlib import Path
import sys
work = Path(sys.argv[1])
path = work / "code/vlm_dflash/serving/sglang_worker.py"
text = path.read_text()
marker = '    """Install borrowed-page execution or the native capture-only control."""\n'
assert text.count(marker) == 1
hook = """    if os.environ.get("VELA_VERIFY_DECODE_PROBE"):
        from research.vela_v2_sglang_verify_decode_probe_4090.probe import install
        install()
"""
path.write_text(text.replace(marker, marker + hook, 1))
a = json.loads((work / "raw/reference-ar.json").read_text())
b = json.loads((work / "raw/reference-verify.json").read_text())
def row(source):
    return next(item for item in source["cases"][0]["requests"] if item["session_id"] == "625-1")
first, second = row(a), row(b)
assert first["prompt_token_count"] == second["prompt_token_count"]
position = next(i for i, (left, right) in enumerate(zip(first["tokens"], second["tokens"])) if left != right)
assert position == 20
info = {"session": "625-1", "output_position": position + 1,
        "query_position": first["prompt_token_count"] + position - 1, "query_token": first["tokens"][position - 1]}
for key in ("ar", "observe", "replace"):
    (work / "raw" / (key + "-settings.json")).write_text(json.dumps({**info, "mode": key})+"\n")
PY2
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv >"$work/raw/gpu.csv"
for arm in ar observe replace; do
  export VELA_VERIFY_DECODE_PROBE
  VELA_VERIFY_DECODE_PROBE=$(cat "$work/raw/$arm-settings.json")
  flags=(--arm ar)
  if [[ "$arm" != ar ]]; then
    flags=(--arm borrowed --draft "$base/native-v2/sglang-draft" --visual-route attention:32:33
      --visual-route-backend triton --speculative-tokens 1)
  fi
  rc=0
  "$py" -u research/vela_v2_sglang_video_budget_4090/video_qa.py "${common[@]}" "${flags[@]}" \
    --engine-options "$work/raw/deterministic.json" \
    --output "$work/raw/$arm.json" >"$work/raw/$arm.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$work/raw/$arm.exit"
  printf '%s %s\n' "$arm" "$rc"
  tail -n 6 "$work/raw/$arm.log"
  if ((rc != 0)); then exit "$rc"; fi
done
