# Sprint 3 — Qwen3.6-35B-A3B on 2×Ascend 910B3 (full BF16) and the ACLGraph probe

Date: 2026-12-08 · Branch: `feat/npu-s3-qwen36-aclgraph` ·
Ascend 910B3 (4-card pod `ascend910b3-node-b`) · CANN 9.0.0 · torch 2.10.0+cpu ·
torch-npu 2.10.0 · transformers 5.12.1 · Python 3.10.12

Every number below is read from a machine-readable artifact under
`<shared-volume>/npu_v2/runs/sprint3_node_b/`; the matching compact document is
[docs/npu/sprint3_node_b_qwen36_aclgraph.json](../docs/npu/sprint3_node_b_qwen36_aclgraph.json).
Nothing is extrapolated. Node names are anonymized as `ascend910b3-node-b` and
the shared volume as `<shared-volume>`.

Scope:

1. Run the 400K DFlash and 400K DSpark drafters against **Qwen3.6-35B-A3B**
   (35B MoE, 40 layers, hybrid GatedDeltaNet / full attention) on two 910B3
   cards in **full BF16**, with no quantization, no CPU offload and no input
   truncation, while `npu:2`/`npu:3` stay idle.
2. Diagnose the parallel-verification quality drop on the hybrid recurrent
   target and quantify the NPU verify-step cost.
3. Measure `torch.npu.NPUGraph` (ACLGraph) capturability and latency on an
   exclusive `npu:0` with the 200K DSpark drafter and a Qwen3-VL-8B decode step.

## 1. Target placement (uniform for every arm)

| item | value |
| --- | --- |
| target | Qwen3.6-35B-A3B (`qwen3_5_moe`), BF16 |
| layers | 40: 30 GatedDeltaNet linear-attention + 10 full-attention |
| experts | 256 routed, 8 active; hidden 2048; interleaved MRoPE [11, 11, 10] |
| `npu:0` | `model.visual`, `language_model.embed_tokens`, decoder layers 0–19, drafter |
| `npu:1` | decoder layers 20–39, final norm, `lm_head` |
| idle | `npu:2`, `npu:3` (verified before/after every timed arm) |
| eval | greedy, `temperature=0`, `max_new_tokens=64`, block size 8 |
| panel | zero-leakage DocVQA `trainpage` split |

Both arms use the same two-card split, so the AR baseline and every speculative
arm share one memory layout and one HCCS fabric path. Peak HBM is read from the
eval result's `device_memory.peak_allocated_gb`.

## 2. Engineering fixes found while porting to the sharded hybrid target

1. **Accelerate shared-state misalignment** (`vlm_dflash/target/load.py`).
   With an explicit `device_map`, accelerate's top-level `_hf_hook` settled on
   `npu:1` while the embeddings and inputs enter on `npu:0`, and the shared
   `language_model.rotary_emb` buffers (`inv_freq`, `original_inv_freq`) were
   left on CPU. Prefill then built `position_ids` on `npu:1` and multiplied them
   by a CPU `inv_freq`, raising a cross-device matmul inside the rotary. The new
   `_align_accelerate_shared_state` pins the top hook and the rotary-buffer hooks
   to the embedding device and moves those buffers there; every decoder layer's
   own hook still relocates its shard's inputs.
2. **DSpark Markov head across the lm_head shard** (`vlm_dflash/dspark/model.py`).
   On a mapped target the accelerate hook returns `lm_head` logits from the
   `npu:1` shard, while `markov_w1`/`markov_w2` live with the drafter on
   `npu:0`. The sampler now gathers the logits **and** the anchor token ids onto
   the draft device before chaining slots. A two-device regression test
   (`tests/test_dspark.py`) reproduces the mapped-head layout and asserts the
   returned tokens stay on the draft device.
3. **Explicit warning for non-rollbackable parallel verification**
   (`vlm_dflash/dflash/draft_model.py`). When the target adapter reports
   `cache_crop_rollback=False` and parallel verification is requested, the
   speculative loop now warns that rejected tokens permanently perturb the
   recurrent state and that sequential verification is the faithful mode.

## 3. B1 — 400K drafters on Qwen3.6-35B-A3B

All rows: 2×910B3, full BF16, greedy, 64 new tokens, `npu:2`/`npu:3` idle.

| arm | prompts | mean AL | acceptance | AR tok/s | spec tok/s | speedup vs AR | peak HBM `npu:0` / `npu:1` | exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 400K DFlash, sequential | 64 | 3.510 | 0.392 | 1.661 | 0.629 | 0.384× | 38.10 / 35.00 GB | 52/64 |
| 400K DFlash, parallel | 64 | 2.294 | 0.196 | 1.756 | 0.817 | 0.519× | 38.10 / 35.00 GB | 21/64 |
| 400K DSpark, sequential | 16 | 4.188 | 0.446 | 1.668 | 0.599 | 0.364× | 37.19 / 35.00 GB | 13/16 |
| 400K DSpark, parallel | 2 | 2.581 | 0.208 | 1.857 | 0.917 | 0.494× | 36.82 / 34.98 GB | 1/2 |

`spec tok/s` is `new_tokens / (wall_seconds_per_sample × num_samples)`; the AR
column is the same-arm target-only greedy rerun. The DSpark parallel row is a
2-prompt diagnostic, not a quality estimate.

Per-slot acceptance shows where the parallel arm loses:

| arm | slot 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash sequential | 0.833 | 0.646 | 0.486 | 0.343 | 0.202 | 0.094 | 0.036 | — |
| DFlash parallel | 0.527 | 0.350 | 0.186 | 0.122 | 0.069 | 0.041 | 0.026 | — |
| DSpark sequential | 0.863 | 0.728 | 0.580 | 0.407 | 0.333 | 0.225 | 0.175 | 0.127 |
| DSpark parallel | 0.710 | 0.452 | 0.267 | 0.100 | 0.034 | 0.034 | 0.000 | 0.000 |

### 3.1 Why parallel loses quality: no rollback for GatedDeltaNet state

`Qwen35MoeAdapter` declares `cache_crop_rollback=False`. The cache keeps
per-layer `conv_states` / `recurrent_states` for the 30 GatedDeltaNet layers;
`past_key_values.crop()` trims the full-attention KV only. A parallel verify
feeds the whole drafted block to the target, so every subsequently rejected
token has already been absorbed into the recurrent state and cannot be removed.
The next round then conditions on a prefix the target-only greedy never saw.

Observed effect on the same 64 DocVQA prompts:

- mean accepted length **3.510 → 2.294** (−35%);
- acceptance rate **0.392 → 0.196** (−50%);
- token exactness **52/64 → 21/64** (81% → 33%).

The drafter is not the cause: DFlash and DSpark sequential runs fail on the
**same three prompt ids** among the first 16
(`docvqa-trainpage-003123`, `-001856`, `-000078`), i.e. the residual sequential
mismatches are target-path bf16 effects, not proposal effects.

`scripts/npu_gate/seq_margin_probe.py` reloaded the target for those three ids
and confirmed the diagnosis: `generate()` is deterministic, it reproduces the
stored target-only anchor, and the top-1 vs top-2 logit gap at the first
divergent step is **0.125 on all three** (one bf16 quantization step), with only
1–3 of the 25–64 scored steps below 0.5. A position-encoding defect (for example
3-row vs 4-row MRoPE) would show a wide margin; the observed near-ties cannot be
removed by any verification scheme.

### 3.2 Verify-step cost on the NPU (measured, not extrapolated)

`target_verify_seconds_per_sample / (target_forward_calls / num_samples)` gives
the per-call target forward cost. Sequential verification issues one 1-token
forward per decision; parallel issues one 8-token forward per round.

| measurement | per call | per position |
| --- | ---: | ---: |
| 1-token verify (DFlash sequential, 64) | 1.351 s | 1.351 s |
| 8-token verify (DFlash parallel, 64) | 2.173 s | 0.272 s |
| 1-token verify (DSpark sequential, 16) | 1.396 s | 1.396 s |
| 8-token verify (DSpark parallel, 2) | 2.374 s | 0.297 s |

Two conclusions:

1. One 8-token verify call costs only **1.61–1.70×** a 1-token call, i.e. the
   block is **4.7–5.0× cheaper per position**. Compute-wise the parallel round
   is the efficient one; its loss is the GDN pollution above, not kernel
   throughput.
2. Relative to the AR decode token (0.569 s/token in the DFlash parallel arm,
   0.539 s/token in the DSpark parallel arm), an 8-token verify call is
   **3.8–4.4×** a decode token. Sequential verify calls are even costlier per
   token (~1.35–1.40 s) because each call materializes `output_hidden_states`
   for all 40 sharded layers and the NPU stack has no FLA kernels, so
   GatedDeltaNet runs the torch-reference path. This is why every sequential
   arm is slower than its AR baseline (0.36–0.38×) despite an AL of 3.5–4.2.

### 3.3 Reproduction

```bash
# 2-card full-BF16 eval, sequential (faithful) or parallel (diagnostic)
ASCEND_RT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
  python -m vlm_dflash eval <shared-volume>/npu_v2/runs/sprint3_node_b/qwen36_dflash_docvqa64 \
  --num-prompts 64 --max-new-tokens 64 --verification sequential --tag seq
```

## 4. B2 — ACLGraph / `torch.npu.NPUGraph` on exclusive `npu:0`

Probe: `scripts/npu_gate/npu_graph_probe.py`, one idle card, CANN 9.0.0,
20 timed replays after capture. Every section captured successfully; no
dynamic-operator refusal was hit for these fixed shapes.

| region | shape | eager ms | graph ms | speedup | replay max abs vs eager |
| --- | --- | ---: | ---: | ---: | ---: |
| MLP | 9×4096 → 12288 → 4096 | 0.1587 | 0.1691 | 0.94× | 0.0 |
| 200K DSpark drafter | 3 layers, hidden 4096, block 9, ctx 512 | 8.928 | 4.314 | **2.07×** | 0.0 |
| Qwen3-VL-8B decode | `StaticCache(96)`, prompt 64, 1-token step | 83.216 | 24.894 | **3.34×** | 3.07 |

Reading:

- The tiny MLP is already dispatch-bound at ~0.16 ms; graph replay brings no
  benefit (0.94×), so the win is not a universal "graph is faster" claim.
- The real drafter forward halves its wall time (8.93 → 4.31 ms, 2.07×) with
  **bitwise-identical replay** (max abs 0.0). This is the reusable result: the
  3-layer DSpark forward is capturable and profitable.
- A single Qwen3-VL-8B decode step drops from 83.2 → 24.9 ms (3.34×) with a
  preallocated `StaticCache`. Replay parity is 3.07 in absolute bf16 logit
  space, so before using graph replay inside eval/benchmark one must validate
  argmax agreement per token; the probe reports the raw difference rather than
  claiming parity.
- Capturability requires static shapes: a fixed `StaticCache` length for the
  target and `use_cache=False` for the drafter. Growing `DynamicCache` sizing or
  data-dependent control flow would need padding/bucketing before capture.

## 5. Boundaries

- **Parallel / strict / tree verification on `qwen3_5_moe` is not faithful.**
  The adapter keeps recurrent state that cannot be cropped; only sequential
  verification never feeds a rejected token to the target. Parallel results are
  reported as diagnostics, matching the runtime warning added in this sprint.
- **Sequential speculation is slower than AR on this stack.** AL 3.5–4.2 does
  not translate into wall-clock speedup because each 1-token verify carries
  all-layer hidden states through 40 sharded layers, and GatedDeltaNet runs a
  torch-reference path (no FLA kernel on NPU).
- **B1 timing is full BF16, 2 cards only.** Peak 38.10 / 35.00 GB leaves 23–26 GB
  free per card; no quantization, offload or truncation was used, and
  `npu:2`/`npu:3` were idle for every timed arm.
- **B2 covers fixed shapes only.** End-to-end generation, variable block widths
  and multi-step cache growth were not captured; the Qwen3-VL replay delta
  (3.07) needs argmax-level validation before production use.
- The DSpark parallel AL (2.581) uses 2 prompts and is indicative only. The
  16-prompt DSpark sequential arm is the quality comparison for the 35B target.

## 6. Validation

Every check below ran on Node B against the mirror whose four touched source
files match the local worktree by md5.

| check | command | result |
| --- | --- | --- |
| full unit suite | `pytest tests -q` (Node B venv, real 910B3 host) | **106 passed, 2 failed, 0 errors, 0 skipped** (108 collected) |
| device-map module | `pytest tests/test_target_device_map.py -q` | **18 passed** |
| DSpark cross-shard test | `pytest tests/test_dspark.py -k sharded_lm_head -q` | **1 passed** on `npu:0`/`npu:1` |
| docs links | `python scripts/check_docs.py` | **docs OK**: 395 relative links, 443 referenced paths, 166 CLI flags |
| JSON artifact | `json.load(docs/npu/sprint3_node_b_qwen36_aclgraph.json)` | valid |
| redaction | grep over every changed and new file | **0 matches** for the account, host, IP and port tokens |
| NPUs before/after | `npu-smi info` | 4/4 OK, "No running processes found" on `npu:0`–`npu:3` |

The two full-suite failures are host-inherent, not regressions:

- `tests/test_npu_runtime.py::test_fake_npu_resolution_never_returns_cpu_or_cuda`
  injects a fake NPU module and expects resolution to fail loudly;
- `tests/test_npu_runtime.py::test_environment_report_is_import_safe_without_npu`
  asserts `report["npu"]["available"] is False`.

Both assert the absence of an NPU and fail by construction on a live Ascend
node; they are CPU-only CI guards. No other test fails.

The 2-NPU test exercises this sprint's exact DSpark failure mode: a `lm_head`
shard on `npu:1` returns logits while the Markov head lives with the drafter on
`npu:0`. It asserts the sampled block is returned on the draft device.

## 7. Artifacts

| file | content |
| --- | --- |
| `<shared-volume>/npu_v2/runs/sprint3_node_b/b1/dflash_seq_metrics.json` | DFlash sequential, 64 prompts |
| `<shared-volume>/npu_v2/runs/sprint3_node_b/b1/dflash_parallel_metrics.json` | DFlash parallel, 64 prompts |
| `<shared-volume>/npu_v2/runs/sprint3_node_b/b1/dspark_seq16_metrics.json` | DSpark sequential, 16 prompts |
| `<shared-volume>/npu_v2/runs/sprint3_node_b/b1/dspark_par2_metrics.json` | DSpark parallel, 2 prompts |
| `<shared-volume>/npu_v2/runs/sprint3_node_b/b1/dspark_seq_margin.json` | sequential mismatch margins |
| `<shared-volume>/npu_v2/runs/sprint3_node_b/b2/npu_graph_probe.json` | ACLGraph probe |
| [sprint3_node_b_qwen36_aclgraph.json](../docs/npu/sprint3_node_b_qwen36_aclgraph.json) | compact summary |

An earlier Phase 3 baseline for the same pods is in
[PHASE3_NPU_V2_BENCHMARK_REPORT.md](PHASE3_NPU_V2_BENCHMARK_REPORT.md).
