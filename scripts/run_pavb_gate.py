#!/usr/bin/env python3
"""Run the four-comparison G0 gate on an already frozen PAVB campaign."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_pavb_campaign as campaign
from vlm_dflash.utils import read_json, write_json


ARMS = ("projected_topk", "query_only", "calibrate", "distilled_cross_head")
LABELS = ("Projected Top-128", "Borrowed Q-only", "PAVB 500 步纯蒸馏", "PAVB 2,500 步联合")


def gate_plan(plan, work):
    plan = deepcopy(plan)
    stages = plan["stages"]
    for panel in campaign.PANELS:
        stage = deepcopy(stages[f"eval-distilled_cross_head-{panel}"])
        stage["dependencies"] = ["calibrate"]
        stage["artifact"] = str(work / "eval" / f"calibrate-{panel}.json")
        command = stage["command"]
        command[command.index("--checkpoint") + 1] = stages["calibrate"]["artifact"]
        command[command.index("--output") + 1] = stage["artifact"]
        stages[f"eval-calibrate-{panel}"] = stage
    included = [*ARMS, *(f"eval-{arm}-{panel}" for arm in ARMS for panel in campaign.PANELS)]
    if "prepare-cache" in stages:
        included.insert(0, "prepare-cache")
    plan["stages"] = {name: stages[name] for name in included}
    return plan


def render_gate(result):
    header = [f"{panel} ({result['panel_sample_counts'][panel]})" for panel in campaign.PANELS]
    lines = [
        "# G0 的 480 图留出对照", "",
        "AL 为生成 token 数除以验证轮次。宏平均对三组等权，差值相对于 Projected Top-128。", "",
        "| 训练臂 | " + " | ".join(header) + " | 宏平均 AL | ΔAL | 配对 95% 区间 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in zip(ARMS, LABELS, strict=True):
        record = result["arms"][arm]
        values = [f"{record['panels'][panel]['al']:.4f}" for panel in campaign.PANELS]
        low, high = record["macro_delta_95pct"]
        lines.append(f"| {label} | " + " | ".join(values)
                     + f" | {record['macro_al']:.4f} | {record['macro_delta_al']:+.4f} | [{low:+.4f}, {high:+.4f}] |")
    gate = result["joint_gate"]
    point = "达到" if gate["point_estimate_pass"] else "低于"
    interval = "达到" if gate["lower_ci_pass"] else "低于"
    lines += ["", f"联合训练臂点估计{point} −0.03 门槛，配对 95% 区间下界{interval}门槛。"
              f"宏平均 AL 保留 {gate['retained_al_fraction']:.2%}，草稿私有视觉 KV 为 0 字节。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--device")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    plan = gate_plan(read_json(work / "plan.json"), work)
    if not args.summarize:
        if not args.device:
            parser.error("Evaluation requires a CUDA device.")
        stages = [f"eval-{arm}-{name}" for arm in (args.arms or ARMS) for name in campaign.PANELS]
        campaign.run(work, plan, stages, args.device)
        return
    if sum(panel["sample_count"] for panel in plan["heldout"].values()) != 480:
        raise ValueError("The G0 gate requires all 480 held-out requests.")
    for arm in ARMS:
        stage = plan["stages"][arm]
        command = stage["command"]
        steps = int(command[command.index("--steps") + 1])
        if steps != (500 if arm == "calibrate" else 2500):
            raise ValueError(f"{arm} does not use the prescribed gate training budget.")
        record = read_json(Path(stage["artifact"]).with_name("train_summary.json"))
        if record["stopped_at"] != steps:
            raise ValueError(f"{arm} stopped before its planned {steps} updates.")
    original_arms = campaign.ARMS
    try:
        campaign.ARMS = ARMS
        # The frozen campaign owns its own summary path and source digest.
        with TemporaryDirectory(prefix=".gate-summary-", dir=work) as tmp:
            summary_work = Path(tmp)
            (summary_work / "allocations").symlink_to(work / "allocations", target_is_directory=True)
            campaign.summarize(summary_work, plan)
            result = read_json(summary_work / "summary.json")
    finally:
        campaign.ARMS = original_arms
    joint = result["arms"]["distilled_cross_head"]
    retained = joint["macro_al"] / result["arms"]["projected_topk"]["macro_al"]
    result["joint_gate"] = {"minimum_delta_al": -0.03, "point_estimate_pass": joint["macro_delta_al"] >= -0.03,
                            "lower_ci_pass": joint["macro_delta_95pct"][0] >= -0.03,
                            "retained_al_fraction": retained, "retention_at_least_98_8_percent": retained >= 0.988,
                            "private_visual_kv_bytes": 0}
    write_json(work / "gate-480-summary.json", result)
    markdown = work / "gate-480-summary.md"
    partial = markdown.with_suffix(".md.partial")
    partial.write_text(render_gate(result), encoding="utf-8")
    partial.replace(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
