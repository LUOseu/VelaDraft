"""Measure real borrowed student forwards without syncing inside the update."""

import json
import sys

import torch

from vlm_dflash import cli
from vlm_dflash.dflash import train_opd


def main():
    forward = train_opd._borrowed_anchor_states
    events = []

    def measured(*args, **kwargs):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        output = forward(*args, **kwargs)
        end.record()
        events.append((start, end))
        return output

    train_opd._borrowed_anchor_states = measured
    try:
        status = cli.main(sys.argv[2:])
    finally:
        train_opd._borrowed_anchor_states = forward
    if status == 0:
        torch.cuda.synchronize()
        with open(sys.argv[1], "x") as output:
            json.dump([start.elapsed_time(end) for start, end in events], output, allow_nan=False)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
