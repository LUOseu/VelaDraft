"""Compare both scorers on the same native request rows and committed queries."""

import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import benchmark_native_visual_sglang
from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter


_select_batch = NativeVisualRouter.select_batch


def _audit(self, runner, batch, requests):
    selected = _select_batch(self, runner, batch, requests)
    ref = NativeVisualRouter(self.route, self.layer)
    ref.scale = self.scale
    expected = _select_batch(ref, runner, batch, requests)
    tensor = torch.stack([
        (selected == expected).all(1).sum(),
        ((selected == expected) & (selected >= 0)).sum(),
    ])
    matches, ordinal_matches = tensor.tolist()
    print("VELA_PAGED_ROUTE_AUDIT " + json.dumps({
        "batch": len(requests), "positions_equal": matches, "equal_ranked_slots": ordinal_matches,
        "expected_valid_slots": int((expected >= 0).sum()),
    }), flush=True)
    return selected


NativeVisualRouter.select_batch = _audit


if __name__ == "__main__":
    benchmark_native_visual_sglang.main()
