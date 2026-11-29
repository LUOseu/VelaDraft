"""Render the acceptance curves of the measured single-A800 P0 smoke."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
STYLE = {
    "projected-full": ("Projected full", "#226683", "-"),
    "projected-topk": ("Projected Top-128", "#226683", "--"),
    "borrowed-full": ("Borrowed full", "#ac5029", "-"),
    "borrowed-topk": ("Borrowed Top-128", "#ac5029", "--"),
}


def main():
    result = json.loads((ROOT / "p0-smoke.json").read_text())
    if result["arms"].keys() != STYLE.keys():
        raise ValueError("The plot requires completed measurements for all four arms.")
    fig, (steps, hours) = plt.subplots(1, 2, figsize=(8.1, 3.1), sharey=True)
    for name, (label, color, linestyle) in STYLE.items():
        points = result["arms"][name]["points"]
        al = [point["al"] for point in points]
        kwargs = dict(color=color, linestyle=linestyle, marker="o", markersize=4, linewidth=1.5, label=label)
        steps.plot([point["step"] for point in points], al, **kwargs)
        hours.plot([3600 * point["allocated_gpu_hours"] for point in points], al, **kwargs)
    steps.set(xlabel="Completed optimizer updates", ylabel="Acceptance length", xticks=(2, 4, 6, 8))
    hours.set(xlabel="Allocated GPU seconds to checkpoint")
    for axis in (steps, hours):
        axis.grid(axis="y", color="#d8dce1", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(*steps.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.11, right=.98, bottom=.24, top=.82, wspace=.13)
    fig.text(.11, .04, "Development smoke, one A800, one training seed, four held-out images per checkpoint.",
             fontsize=8, color="#4d5560")
    fig.savefig(ROOT / "p0-smoke.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(ROOT / "p0-smoke.png", dpi=300)


if __name__ == "__main__":
    main()
