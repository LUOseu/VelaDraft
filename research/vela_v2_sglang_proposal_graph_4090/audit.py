"""Compare eager and graphed draft hidden states on the same live proposal inputs."""

from collections import Counter
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import benchmark_native_visual_sglang as bench
from vlm_dflash.serving.sglang_worker import _VelaWorker


_propose = _VelaWorker._vela_propose
_checks = Counter()


def _audit(worker, proposal, forward_batch, positions):
    config = worker._vela_graph_config
    batch_size = len(proposal.requests)
    if config is None or not config.fits(proposal) or _checks[batch_size] >= 24:
        return _propose(worker, proposal, forward_batch, positions)
    worker._vela_round = proposal
    eager = worker.draft_model(
        input_ids=forward_batch.input_ids, positions=positions, forward_batch=forward_batch,
        input_embeds=forward_batch.input_embeds.clone(),
    ).hidden_states
    new_capture = batch_size not in worker._vela_graphs
    result = _propose(worker, proposal, forward_batch, positions)
    graphed = result.hidden_states
    _checks[batch_size] += 1
    print("VELA_PROPOSAL_AUDIT " + json.dumps({
        "batch": batch_size, "first_capture": new_capture, "rows": eager.size(0),
        "text_width": proposal.text_width, "visual_width": proposal.borrowed.slots.size(1),
        "equal": torch.equal(eager, graphed),
        "max_absolute_difference": float((eager.float() - graphed.float()).abs().max()),
    }, allow_nan=False), flush=True)
    return result


_VelaWorker._vela_propose = _audit


if __name__ == "__main__":
    bench.main()
