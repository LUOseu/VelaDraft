#!/usr/bin/env bash
set -euo pipefail
work=$1
base=${VELA_ASSET_ROOT:-/root/autodl-tmp/veladraft-v2}
captures=${VELA_VIDEO_CAPTURES:-"$base/video-native-pilot"}
py=${VELA_PYTHON:-"$base/venv/bin/python"}
cd "$work/code"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GLOO_SOCKET_IFNAME=lo
mkdir -p "$work/raw"
panel=$work/four-captures
"$py" research/vela_v2_training_mesh_4090/link_video_features.py --features \
  "$captures/sav-16k/features" "$captures/625-32k/features" \
  "$captures/625-16k/features" "$captures/sav-32k/features" \
  --view-ids sav16 mme32 mme16 sav32 --out "$panel"
cp "$panel/index.jsonl" "$panel/manifest.json" "$work/raw/"
{
  uname -srm
  lscpu
  cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max
  "$py" -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'
} >"$work/raw/platform.txt"
for arm in base-a bucket-a bucket-b base-b; do
  flags=()
  if [[ "$arm" == bucket-* ]]; then flags+=(--length-bucket-steps 2); fi
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$arm"
  rc=0
  TIMEFORMAT=%R
  { time "$py" -m torch.distributed.run --standalone --local-addr 127.0.0.1 --nproc-per-node=2 \
    research/vela_v2_length_buckets_gloo/audit_schedule.py --backend gloo --cpu-threads 6 \
    --context-parallel-size 1 --draft-dtype bfloat16 --steps 2 --anchors 2 \
    --visual-chunk-rows 1024 --grad-bucket-mib 64 --profile-phases --no-save-weights \
    --features "$panel" --contract "$base/pilot_v2/contract.json" \
    --checkpoint "$base/assets/dflash/ckpt_final.pt" --out "$work/raw/$arm" "${flags[@]}" \
    >"$work/raw/$arm.log" 2>&1; } 2>"$work/raw/$arm.wall" || rc=$?
  printf '%s\n' "$rc" >"$work/raw/$arm.exit"
  if ((rc != 0)); then
    tail -n 40 "$work/raw/$arm.log" >&2
    exit "$rc"
  fi
done
