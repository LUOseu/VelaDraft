#!/usr/bin/env bash
# Finish the authorized Phase 5 pipeline on the same guarded GPU as the smoke.
set -euo pipefail
phase5=${1:?phase5 run directory}
source=${2:?frozen source directory}
phase6=${3:?phase6 run directory}
gpu=3
sg=/home/lyh/vela-g0-scale-20261130/g1-sglang-0523/venv/bin/python
assets=/tmp/vela-g0-ssd-20261130.q9cdF7
suite=/home/lyh/vela-g0-scale-20261130
export_dir=/tmp/vela_serve_v3/exports/pavb_unified_v3
export CUDA_VISIBLE_DEVICES="$gpu" VELA_PHASE2_GPU="$gpu" VELA_PHASE34_GPU="$gpu"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$source:$phase6/gates" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export CUDA_HOME="$assets/g1-cuda-components-13.0/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_CACHE_DIR="$assets/g1-native/triton"
export FLASHINFER_WORKSPACE_BASE="$assets/g1-native/flashinfer"
export XDG_CACHE_HOME="$assets/g1-native/xdg-cache"
export FLASHINFER_CUDA_ARCH_LIST=8.6 PYTHONUNBUFFERED=1
cd "$source"
exec >>"$phase5/continuation.log" 2>&1
result=1
trap 'printf "%s\n" "$result" > "$phase5/continuation.exit"' EXIT
exec 9>"$phase5/continuation.lock"
flock -n 9
while [[ ! -s "$phase5/smoke.exit" ]]; do sleep 5; done
[[ "$(cat "$phase5/smoke.exit")" == 0 ]]
exec 8>/tmp/vela_serve_v3/.sprint5a-gpu-3.lock
until flock -n 8; do sleep 2; done
while true; do
    pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    mem=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ -z "$pids" && "$mem" =~ ^[0-9]+$ && "$mem" -lt 500 ]]; then break; fi
    sleep 5
done
date -Is
df -h / /home
common=(--work-dir "$phase5/unified" --smoke-run "$phase5/train/mixed_smoke" --export-dir "$export_dir")
bash scripts/velaserve_suite/run_phase5_mixed_train.sh "${common[@]}" --export-only

# Keep the upgraded live gate on the same prompt, frame geometry and decode
# budget as the accepted pre-training 32K gate.
gate="$phase5/live-upgraded-32768"
if [[ ! -f "$gate.exit" ]]; then
    printf '%s\n' '{"attention_backend":"triton","page_size":16,"sampling_backend":"pytorch","cuda_graph_config":{"decode":{"backend":"full","max_bs":1,"bs":[1]},"prefill":{"backend":"disabled"}}}' > "$gate-options.json"
    rc=0
    "$sg" - "$phase6/gates/panel.py" "$gate" "$assets" "$suite" "$export_dir" <<'PY' || rc=$?
import sys
from pathlib import Path
import os
from scripts.velaserve_suite.campaign import execute_guarded

panel, output, assets, suite, draft = map(Path, sys.argv[1:])
cmd = [sys.executable, str(panel), "--target", str(assets / "target8b"), "--arm", "borrowed",
       "--draft", str(draft), "--speculative-tokens", "7",
       "--visual-route", "page-summary:32:33:64:8:0.8:cooldown",
       "--proposal-graph-batches", "1", "--proposal-graph-text", "4096",
       "--proposal-graph-visual", "1216", "--text-kv-pool-tokens", "8192",
       "--verify-roofline-2d", "--compact-target-graph-batches", "1",
       "--engine-options", str(output) + "-options.json", "--target-graph", "--max-num-seqs", "1",
       "--video-mme", str(suite / "g1-videomme/annotations.parquet"),
       "--videos-dir", str(suite / "g1-cooldown-video-1201/videos"),
       "--video-id", "316", "--video-description", "--video-height", "256", "--video-width", "512",
       "--video-frames", "512", "--video-decoder", "decord", "--gpu-memory-utilization", "0.72",
       "--warmup", "1", "--new-tokens", "128", "--ignore-eos", "--requests", "1", "--concurrency", "1",
       "--repeats", "1", "--timeout", "300", "--output", str(output) + ".json"]
report = execute_guarded(cmd, gpu=3, log=Path(str(output) + ".log"), environment=os.environ.copy(),
                         disk_floor=10_000_000_000)
print(report)
raise SystemExit(report["returncode"])
PY
    printf '%s\n' "$rc" > "$gate.exit"
fi

# Reentry reuses the verified continuation and native export, then runs paired AL.
bash scripts/velaserve_suite/run_phase5_mixed_train.sh "${common[@]}"
[[ "$(cat "$gate.exit")" == 0 ]]
"$sg" - "$phase5" <<'PY'
import json
import sys
from pathlib import Path
from scripts.velaserve_suite.phase6_pool import write_status

root = Path(sys.argv[1])
phase5 = json.loads((root / "unified/phase5_status.json").read_text())
live = json.loads((root / "live-upgraded-32768.json").read_text())
assert phase5["status"] == live["status"] == "complete"
case, = live["cases"]
request, = case["requests"]
if request["status"] != "completed" or request["native_video"]["video_tokens"] != 32768:
    raise RuntimeError("Upgraded 32K receipt did not contain a completed exact-context request.")
export = phase5["export"]
write_status(root / "release.json", {
    "status": "complete", "export_dir": export["export_dir"], "weights_sha256": export["weights_sha256"],
})
PY
result=0
