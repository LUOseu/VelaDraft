#!/usr/bin/env bash
# Reuse the verified Sprint 3+4 probe drivers against this sprint's frozen source.
set -euo pipefail
root=$1
prior=$2
mkdir -p "$root/gates"
if [[ ! -e "$root/gates/source" ]]; then
    ln -s "$root/source" "$root/gates/source"
fi
for file in panel.py activate_stage_hooks.py phase2_stages.py kernel_benchmark.py phase1-target.csv \
            prefill_envelopes.py summarize_video_gate.py; do
    cp "$prior/$file" "$root/gates/$file"
done
python3 - "$prior/queue.sh" "$root/gates/queue.sh" "$root/gates" <<'PY'
from pathlib import Path
import sys
import re
import os

prior, destination, root = sys.argv[1:]
text = Path(prior).read_text()
assert text.count("root=/tmp/vela_serve_v3/phase34\n") == 1
text = text.replace("root=/tmp/vela_serve_v3/phase34\n", 'root="' + root + '"\n', 1)
anchor = 'cd "$root"\nexec 9>'
assert text.count(anchor) == 1
text = text.replace(anchor, 'devices=("${VELA_GATE_GPU:?}")\n' + anchor, 1)
text = re.sub(r'(?m)^(    (?:pids|used)=\$\(nvidia-smi .*?\))$', r'\1 || return 1', text)
if os.environ.get("VELA_SPRINT5B") == "1":
    assert text.count("        frames=(512)\n") == 1
    text = text.replace("        frames=(512)\n", "        frames=(256 512)\n", 1)
    text = text.replace("    export VELA_PHASE34_RADIX=0", "    unset VELA_SGLANG_ROUTE_TRACE\n    export VELA_PHASE34_RADIX=0", 1)
    text = text.replace("        export VELA_PHASE34_RADIX=1", "        export VELA_PHASE34_RADIX=1 VELA_SGLANG_ROUTE_TRACE=1", 1)
Path(destination).write_text(text)
stage = Path(root) / "phase2_stages.py"
source = stage.read_text()
# Vela's sampler can call the instrumented native sampler through super().
# The inner detail interval is covered by its outer interval of the same kind.
if "    def wrap(cls, method, phase, *, detail=False):" in source:
    replacements = (
        ("    nested = False\n\n    def wrap(", "    nested = False\n    detail_active = set()\n\n    def wrap("),
        ("if current is None or (nested and not detail) or torch.cuda.is_current_stream_capturing():",
         "if current is None or (phase in detail_active if detail else nested) or torch.cuda.is_current_stream_capturing():"),
        ("            if not detail:\n                nested = True\n",
         "            if detail:\n                detail_active.add(phase)\n            else:\n                nested = True\n"),
        ("                if not detail:\n                    nested = False\n",
         "                if detail:\n                    detail_active.remove(phase)\n                else:\n                    nested = False\n"),
    )
    for before, after in replacements:
        assert source.count(before) == 1
        source = source.replace(before, after, 1)
needle = '            current["step"] = batch.forward_iter\n'
assert source.count(needle) == 1
stage.write_text(source.replace(
    needle, needle + '            if hasattr(self, "waiting_queue"):\n'
    '                current["waiting_requests"] = len(self.waiting_queue)\n', 1,
))
PY
bash -n "$root/gates/queue.sh"
python3 "$root/gates/activate_stage_hooks.py"
