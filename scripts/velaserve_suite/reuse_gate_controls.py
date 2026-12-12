"""Preserve completed Sprint 5a controls unaffected by the Sprint 5b hotfix."""

import argparse
import json
import os
from pathlib import Path

if __package__:
    from .gates import VISUAL, _video_valid
else:
    from gates import VISUAL, _video_valid


PRIOR_REVISION = "0c368e3c0d0bdb86462a636da1143cd703bd8616"
KERNEL_CONTROLS = ("kernel-grid", "kernel-paired", "envelope")
VIDEO_CONTROLS = tuple(f"{arm}-{visual}" for arm in ("triton-ar", "flashinfer-ar", "flashinfer-vela") for visual in VISUAL)
RADIX_CONTROLS = ("triton-ar-radix-32768",)


def preserve_controls(prior, output):
    # Native AR bypasses VelaVerify and FlashInfer has no compact-width
    # candidates. The hotfix changes Triton compact staging and compact-width
    # scoring, rather than these controls or either kernel arithmetic path.
    if (prior.parent / "revision").read_text().strip() != PRIOR_REVISION:
        raise ValueError("The control source does not have the audited Sprint 5a revision.")
    output.mkdir(parents=True, exist_ok=True)
    reused = []
    for name in (*KERNEL_CONTROLS, *VIDEO_CONTROLS, *RADIX_CONTROLS):
        code = prior / f"{name}.exit"
        report = prior / f"{name}.json"
        if not code.is_file() or code.read_text().strip() != "0" or not report.is_file():
            continue
        if name in (*VIDEO_CONTROLS, *RADIX_CONTROLS):
            data = json.loads(report.read_text())
            if not _video_valid(data, int(name.rsplit("-", 1)[1]), 4 if name in RADIX_CONTROLS else 1):
                continue
        if (output / code.name).exists() or (output / report.name).exists():
            continue
        for src in (report, *sorted(prior.glob(f"{name}.*")), *sorted(prior.glob(f"{name}.stages.jsonl"))):
            if src in (code,) or not src.is_file() or (output / src.name).exists():
                continue
            os.link(src, output / src.name)
        os.link(code, output / code.name)
        reused.append(name)
    path = output / "reused-controls.json"
    previous = json.loads(path.read_text())["cases"] if path.exists() else []
    path.write_text(json.dumps({"revision": PRIOR_REVISION, "source": str(prior),
                                "cases": sorted(set(reused + previous))}, indent=2) + "\n")
    return reused


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print("Preserved completed controls:", ", ".join(preserve_controls(args.prior, args.output)))
