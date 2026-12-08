#!/bin/bash
# Real-hardware gates. Usage: run_gates.sh <label> <npu-count> [--tests]
set -euxo pipefail
LABEL=$1
NPUS=$2
shift 2
REPO=${VELA_NPU_ROOT:-/data/veladraft/npu_v2}/repo
RUNS=${VELA_NPU_ROOT:-/data/veladraft/npu_v2}/runs
source ${VELA_NPU_ROOT:-/data/veladraft/npu_v2}/env.sh
mkdir -p "$RUNS"
/opt/veladraft-env/bin/pip install --no-deps --no-build-isolation -e "$REPO"
/opt/veladraft-env/bin/vlm-dflash doctor --device npu:0 --json | tee "$RUNS/doctor-$LABEL.json" || true
python ${VELA_NPU_ROOT:-/data/veladraft/npu_v2}/scripts/npu_fusion_probe.py | tee "$RUNS/fusion-$LABEL.json" || true
/opt/veladraft-env/bin/torchrun --standalone --nproc-per-node="$NPUS" \
  ${VELA_NPU_ROOT:-/data/veladraft/npu_v2}/scripts/hccl_smoke.py > "$RUNS/hccl-$LABEL.json" 2> "$RUNS/hccl-$LABEL.err" || true
if [ "${1:-}" = "--tests" ]; then
  cd "$REPO"
  /opt/veladraft-env/bin/python -m pytest tests/test_npu_fused_attention.py tests/test_npu_runtime.py tests/test_npu_attention.py \
    -q > "$RUNS/pytest-npu-$LABEL.log" 2>&1 || true
fi
echo GATES_DONE
