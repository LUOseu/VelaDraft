#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
export PYTHONPATH="$repo"
python=${VELASERVE_TRAIN_PYTHON:-/tmp/vela-g0-ssd-20261130.q9cdF7/venv/bin/python}
exec "$python" -m scripts.velaserve_suite.phase5_training "$@"
