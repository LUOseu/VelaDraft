#!/usr/bin/env python3
"""NPU smoke for the routing/bridge components around the fused attention.

Checks page-summary routing and the post-attention value bridge against their
CPU implementations on ``npu:0``, then attempts one tiny borrowed-visual-KV
proposer round. Each section records its own error so an unsupported HF op does
not hide the tensor-level results.
"""

from __future__ import annotations

import copy
import json
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlm_dflash.dflash.post_attention_value_bridge import PostAttentionValueBridge
from vlm_dflash.page_summary_route import VisualPageSummary


def max_abs(left, right):
    return float((left.detach().float().cpu() - right.detach().float().cpu()).abs().max())


def run(checks, name, function):
    try:
        started = time.perf_counter()
        detail = function()
        checks[name] = {"ok": True, "seconds": round(time.perf_counter() - started, 3), **detail}
    except Exception as error:
        checks[name] = {
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(limit=8),
        }
    return checks[name]["ok"]


def page_summary_case():
    torch.manual_seed(2)
    keys = torch.randn(70, 2, 8)
    positions = torch.arange(70)
    query = torch.randn(4, 8)
    cpu = VisualPageSummary.from_keys(keys, positions, page_size=32, sink_tokens=4)
    npu = VisualPageSummary.from_keys(keys.npu(), positions.npu(), page_size=32, sink_tokens=4)
    cpu_scores = cpu.page_scores(query, scale=0.3)
    npu_scores = npu.page_scores(query.npu(), scale=0.3)
    cpu_selection = cpu.select(query, budget=20, scale=0.3)
    npu_selection = npu.select(query.npu(), budget=20, scale=0.3)
    cpu_selection_entropy = cpu.prepare_selection(30).select(query, scale=0.3, measure_entropy=True)
    npu_selection_entropy = npu.prepare_selection(30).select(query.npu(), scale=0.3, measure_entropy=True)
    return {
        "pages": int(cpu.minimum.size(0)),
        "scores_max_abs": max_abs(npu_scores, cpu_scores),
        "selection_equal": bool(torch.equal(npu_selection.cpu(), cpu_selection)),
        "selection_entropy_max_abs": max_abs(npu_selection_entropy[1], cpu_selection_entropy[1]),
        "passed": (
            max_abs(npu_scores, cpu_scores) <= 1e-4
            and torch.equal(npu_selection.cpu(), cpu_selection)
            and max_abs(npu_selection_entropy[1], cpu_selection_entropy[1]) <= 1e-4
        ),
    }


def _compare_state(module, module_npu, projection, projection_npu):
    errors = {}
    for (name, parameter), (npu_name, parameter_npu) in zip(
        module.named_parameters(), module_npu.named_parameters(), strict=True
    ):
        assert name == npu_name
        if parameter.grad is not None:
            errors[name] = max_abs(parameter_npu.grad, parameter.grad)
    if projection.weight.grad is not None:
        errors["local_projection"] = max_abs(projection_npu.weight.grad, projection.weight.grad)
    return errors


def pavb_case(mode):
    torch.manual_seed(4)
    heads, dim, hidden, batch, rows = 4, 8, 24, 2, 5
    visual = torch.randn(batch, heads, rows, dim)
    local = torch.randn(batch, heads, rows, dim)
    bridge = PostAttentionValueBridge(mode, heads, dim, hidden)
    projection = torch.nn.Linear(heads * dim, hidden, bias=False)
    bridge_npu = copy.deepcopy(bridge).npu()
    projection_npu = copy.deepcopy(projection).npu()

    reference = bridge.combine(local, visual, projection)
    actual = bridge_npu.combine(local.npu(), visual.npu(), projection_npu)
    output_error = max_abs(actual, reference)
    reference.square().mean().backward()
    actual.square().mean().backward()
    grad_errors = _compare_state(bridge, bridge_npu, projection, projection_npu)

    detail = {
        "mode": mode,
        "output_max_abs": output_error,
        "grad_max_abs": max(grad_errors.values()) if grad_errors else None,
        "grad_entries": grad_errors,
    }
    if mode == "per_head":
        bridged = PostAttentionValueBridge(mode, heads, dim, hidden, key_bridge=True)
        bridged_npu = copy.deepcopy(bridged).npu()
        query = torch.randn(batch, rows, heads, dim)
        transform_error = max_abs(bridged_npu.transform_visual_query(query.npu()),
                                  bridged.transform_visual_query(query))
        detail["key_bridge_transform_max_abs"] = transform_error
    detail["passed"] = detail["output_max_abs"] <= 1e-4 and (detail["grad_max_abs"] or 0) <= 2e-4
    if mode == "per_head":
        detail["passed"] = detail["passed"] and detail["key_bridge_transform_max_abs"] <= 1e-4
    return detail


def proposer_case():
    from tests.test_shared_visual_proposer import _tiny_model, _two_image_trunk, tiny_draft
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher

    target = _tiny_model().to("npu").eval()
    draft = tiny_draft().to("npu")
    request = _two_image_trunk()
    state = prefill_branch_teacher(target, request)
    ids = request["input_ids"].npu()
    from vlm_dflash.serving import shared_visual_proposer as impl

    borrowed = impl.draft_with_borrowed_visual_kv(draft, target, state, ids, 8, (2, 0))
    materialized = impl.draft_with_borrowed_visual_kv(
        draft, target, state, ids, 8, (2, 0), materialize_reference=True
    )
    difference = max_abs(borrowed, materialized)
    return {
        "shape": list(borrowed.shape),
        "borrowed_vs_materialized_max_abs": difference,
        "requires_grad": bool(borrowed.requires_grad),
        "passed": difference <= 1e-4 and not borrowed.requires_grad,
    }


def main():
    if torch.npu.device_count() < 1:
        raise SystemExit("no NPU device is visible")
    torch.npu.set_device(0)
    checks = {}
    report = {
        "device": torch.npu.get_device_name(0),
        "torch": str(torch.__version__),
    }
    run(checks, "page_summary_route", page_summary_case)
    run(checks, "pavb_per_head", lambda: pavb_case("per_head"))
    run(checks, "pavb_cross_head", lambda: pavb_case("cross_head"))
    run(checks, "shared_visual_proposer", proposer_case)
    report["checks"] = checks
    report["passed"] = all(check["ok"] for check in checks.values())
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
