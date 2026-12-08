# Sprint 1 — Fused Forward/Backward for the NPU Attention Operators

Date: 2026-12-07 · Branch: `feat/npu-v2-hccl-and-operators` ·
Ascend 910B3 · CANN 9.0.0 · torch 2.10.0+cpu · torch-npu 2.10.0 · Python 3.10.12

Every number below is read from a machine-readable artifact under
`<shared-volume>/npu_v2/runs/sprint1_perf/`; the "before" columns
come from the Phase 3 artifacts cited in
[PHASE3_NPU_V2_BENCHMARK_REPORT.md](PHASE3_NPU_V2_BENCHMARK_REPORT.md).
Nothing is extrapolated. Node names are anonymized as
`ascend910b3-node-a` (8-card pod) and `ascend910b3-node-b` (4-card pod).

Scope: remove the two Phase 3 operator bottlenecks —

1. `vlm_dflash/dflash/_visual_sharded_npu.py` ran an eager, materialised
   `[B,H,Q,K]` backward for every visual chunk.
2. `vlm_dflash/dflash/_tri_attention_npu.py` issued one fused call per anchor
   region from a Python loop.

Both are now fused from forward through backward, with the same exact math and
zero silent fallbacks.

## 1. What changed

### 1.1 Visual sharded state (`_visual_sharded_npu.py`)

The autograd function now pairs `npu_fusion_attention` in forward with
`npu_fusion_attention_grad` in backward:

- Forward returns the fused output, the reconstructed `lse =
  softmax_max + log(softmax_sum)` and the raw kernel statistics kept for
  backward. Dead rows (`lse` non-finite) are sanitized before any reduction.
- Backward never materialises `[B,H,Q,K]` scores. It uses the identity
  `dS_total = scale * P * (dO @ V^T − D + grad_lse)` inside the fused kernel,
  takes `dV = dV_fa`, and adds the two log-sum-exp terms with tensor algebra:
  - `dQ_lse = (scale * grad_lse[..., None]) * (P @ K)`, obtained from one extra
    fused forward with the key as value;
  - `dK_lse` only when `need_k`, via the published gradient call with
    `V = zeros`, `dO = scale * grad_lse * Q`, taking its `dV` output;
  - under `frozen_visual_kv=True` (`need_k = need_v = False`) no `dK`/`dV`
    buffers are allocated at all.
- GQA is native: the kernel call advertises `native_gqa: True`; head expansion
  is only used when a kernel version rejects the head ratio, and gradients are
  folded back by summing the grouped heads.
- The eager chunked backward remains only for CPU fakes or a torch_npu without
  `npu_fusion_attention_grad`; the module counters record
  `grad_fused_calls` / `grad_fallback_calls` so a silent fallback is visible.
- `chunk_rows` is raised to `NPU_VISUAL_CHUNK_ROWS = 16384` on the NPU path
  (the CUDA default stays 256). Section 4.3 is the measurement behind it: the
  number of per-chunk autograd states, not the chunk itself, drives peak HBM.

The TND variant (`_NPUFusedTNDState`) got the same fused backward. It also
canonicalises CANN's TND softmax statistics: the tensor is reported as
`[T,H,width]` but stored per sequence as one head-major `[H,n]` block, which is
what the `[T,H]` FP32 factors must be recovered from.

### 1.2 Tri attention (`_tri_attention_npu.py`)

- All visual regions are packed into one TND varlen launch, all text into one,
  and the padded noise/noise regions into one batched call: **3 launches per
  forward** instead of one per anchor.
- Cumulative (inclusive) `actual_seq_qlen` / `actual_seq_kvlen` are built from
  the real per-region lengths (the earlier constant-step accumulation was
  wrong whenever regions differed).
- The per-region log-sum-exp merge is vectorised; the visual-region detection
  now keys on the region's low bound (`low == 0`), which is what actually makes
  `routed_visual_indices` and `frozen_visual_kv` engage.
- Covered by the fake-kernel tests and the real probe for docs, causal,
  routed-visual and frozen-KV, in both bf16 and fp16.

## 2. Real-hardware API contract (Node B, `npu:0`)

`scripts/npu_gate/npu_fusion_probe.py` re-probed the installed build rather
than trusting the docs:

| Contract | Result |
|---|---|
| `npu_fusion_attention` return arity | 7 values; stats FP32 `[B,H,N,8]` (BNSD), `[T,H,8]` (TND) |
| TND statistics storage | per-sequence head-major `[seq][H][n]`; per-sequence reconstruction error 2.4e-7 |
| `npu_fusion_attention_grad` | returns `(dQ,dK,dV,dPse,dSink)` for BNSD and TND |
| Native GQA | accepted for BNSD and TND with `head_num != kv_heads` (`expanded_gqa: False`) |
| bf16 / fp16 | both accepted end-to-end |

The probe artifact is `sprint1_perf/fusion_probe_node_b.json`; stderr contained
only a benign torch_npu internal-format warning (`fusion_probe_node_b.err`).

## 3. Fusion probe — zero fallback evidence

All ten checks pass (`"passed": true`), and the counters prove the fused
gradient ran:

| Case | dtype | output max abs | grad max abs (q/k/v) | grad_fused | grad_fallback | tri_fallback |
|---|---|---:|---|---:|---:|---:|
| visual_state | bf16 | 3.86e-3 | 6.68e-3 / 7.72e-3 / 8.02e-3 | 3 | 0 | 0 |
| visual_state | fp16 | 4.58e-4 | 1.16e-3 / 8.46e-4 / 1.25e-3 | 3 | 0 | 0 |
| tri_docs_causal | bf16 | 7.83e-3 | 1.55e-2 / 1.28e-2 / 1.70e-2 | 3 | 0 | 0 |
| tri_docs_causal | fp16 | 9.21e-4 | 1.78e-3 / 1.57e-3 / 2.61e-3 | 3 | 0 | 0 |
| tri_routed | bf16 | 1.42e-2 | 1.77e-2 / 1.53e-2 / 1.31e-2 | 3 | 0 | 0 |
| tri_routed | fp16 | 8.18e-4 | 1.38e-3 / 1.21e-3 / 1.69e-3 | 3 | 0 | 0 |
| tri_frozen | bf16 | 7.83e-3 | 1.55e-2 / 1.02e-2 / 1.70e-2 | 3 | 0 | 0 |
| tri_frozen | fp16 | 9.21e-4 | 1.78e-3 / 1.57e-3 / 2.09e-3 | 3 | 0 | 0 |

- `frozen_visual_grad_max_abs: 0.0` in both frozen cases: the frozen visual
  K/V receive no gradient, and no extra buffers are allocated for them.
- Visual output is bit-identical on masked rows (`masked_output_max_abs 0.0`),
  the LSE error is 4.8e-7, and `native_gqa` is `True`.
- `grad_fallback_calls == 0` and `tri_fallback_calls == 0` in every check.

## 4. Node B operator benchmarks (910B3, `npu:0`)

### 4.1 Tri-attention — `scripts/benchmark_tri_attention.py`

Shapes and seeds match Phase 3 exactly (5 measured iterations after 2 warmups;
parity is verified independently for mask, forward and backward against dense
SDPA at `atol = rtol = 0.04`).

| Context | Dense total (ms) | Fused before (ms) | Fused after (ms) | Speed-up | Fused fwd / bwd after (ms) |
|---:|---:|---:|---:|---:|---|
| 256 | 2.22 | 158.586 | **33.26** | **4.77×** | 18.27 / 13.77 |
| 2 048 | 2.68 | 158.770 | **33.30** | **4.77×** | 18.13 / 14.15 |
| 8 192 | 8.16 | 168.386 | **51.70** | **3.26×** | 18.43 / 31.42 |

Prepare/merge overhead is 1.18 / 1.13 / 1.78 ms. Fused forward is now
essentially flat in context (18.3 → 18.4 ms) because all regions travel in
three launches; the growth at 8 192 sits in the backward (31.4 ms) and in the
packing of the 4 096-token visual span.

Parity after the rewrite is at least as tight as before: output rel-L2
3.05e-3 / 3.15e-3 / 3.20e-3 (max abs 7.8e-3 / 3.9e-3 / 9.8e-4), gradient rel-L2
4.2e-3–5.7e-3, all finite.

Honest trade-off: peak allocated memory is 45.3 / 600.0 / 2 183.4 MB after,
versus 39.5 / 106.9 / 202.2 MB for the old per-anchor loop and 17.7 / 342.0 /
1 228.4 MB for dense. Packing every region into one TND call trades peak HBM
for launch count; at the longest case the fused arm now uses 1.8× dense peak
(it fits comfortably in 61 GiB HBM). Per-region chunking is the available
fallback if a deployment needs the lower peak.

### 4.2 Visual sharding BF16 — `scripts/benchmark_visual_sharding_bf16.py`

Same 512-query-row, 32-anchor, block-16 geometry as Phase 3; medians of 5
measured iterations. "Fused before" is the Phase 3 fused arm with the old
eager backward.

| Rows | Grads | Fused before fwd/bwd (ms) | Fused after fwd/bwd (ms) | Chunked fwd/bwd (ms) | After vs chunked (total) |
|---:|---|---:|---:|---:|---:|
| 32 768 | q | 11.7 / 62.5 | 10.78 / **13.87** | 30.63 / 28.83 | **2.41× faster** |
| 32 768 | qkv | 11.0 / 75.0 | 10.15 / **22.53** | 30.68 / 31.95 | **1.92× faster** |
| 65 536 | q | 22.0 / 124.7 | 20.53 / **24.98** | 61.42 / 57.98 | **2.62× faster** |
| 65 536 | qkv | 22.9 / 156.0 | 21.03 / **50.56** | 61.29 / 64.34 | **1.75× faster** |
| 131 072 | q | 44.9 / 246.9 | 42.98 / **49.55** | 122.49 / 115.54 | **2.57× faster** |
| 131 072 | qkv | 48.4 / 347.4 | 43.69 / **138.05** | 122.37 / 128.69 | **1.38× faster** |

Backward is 2.5–5.0× faster than the Phase 3 fused arm
(62.5→13.9, 75.0→22.5, 124.7→25.0, 156.0→50.6, 246.9→49.6, 347.4→138.1 ms),
which flips the total-time verdict: in Phase 3 the fused arm was 1.23–1.56×
slower than chunked PyTorch; now it is 1.38–2.62× faster at every measured
context and gradient mode.

Peak allocated HBM after: 428.5 / 611.8 / 691.0 / 1 008.4 / 1 215.9 /
1 804.1 MB (q, qkv at 32K/64K/128K), against 2 656–9 464 MB for the chunked
reference and 1 042–2 203 MB for the Phase 3 fused arm. The 16 384-row chunk
also lowers the fused peak by 1.2–2.4× relative to Phase 3.

Input dtype is bf16 and the kernel gets the native K/V dtype. Parity against
the chunked reference: output rel-L2 1.51e-2 → 2.49e-2, gradients 1.50e-2 →
2.49e-2, all finite — the same envelope as Phase 3.

### 4.3 chunk_rows tuning (which number the NPU path uses)

Sweep at the 128K production geometry, world 1, 512 query rows, 32 heads /
8 KV heads / dim 128 (`sprint1_perf/chunk_rows_sweep.json`):

| chunk_rows | q fwd/bwd (ms) | qkv fwd/bwd (ms) | q peak (GB) | qkv peak (GB) |
|---:|---:|---:|---:|---:|
| 256 | 714.1 / 820.5 | 713.5 / 1 435.5 | 15.87 | 16.53 |
| 2 048 | 86.9 / 106.5 | 92.9 / 226.3 | 2.18 | 2.80 |
| **16 384** | **16.2 / 35.3** | **16.2 / 74.6** | **0.68** | **1.41** |
| 65 536 | 14.2 / 32.2 | 14.1 / 61.5 | 1.33 | 2.65 |

Production shape (world 8, 64 anchors × block 16 = 1 024 query rows,
`sprint1_perf/chunk_rows_production.json`):

| Visual rows | chunk 8 192 fwd/bwd (ms) | chunk 16 384 fwd/bwd (ms) | 8 192 peak (GB) | 16 384 peak (GB) |
|---:|---:|---:|---:|---:|
| 16 384 | 24.46 / 100.07 | 23.14 / 93.89 | 2.93 | 4.18 |
| 131 072 | 201.33 / 839.77 | **192.44 / 780.32** | 10.84 | **8.30** |

`16 384` cuts the 256-row forward cost by ~44× and the peak by ~23×; at the
production 128K point it is also 7% faster (972.8 vs 1 041.1 ms total) and
23% lower-peak than 8 192.
That measurement is committed as `NPU_VISUAL_CHUNK_ROWS = 16384`.

### 4.4 V2 offline training — `scripts/benchmark_v2_training.py`

| Metric | Before | After |
|---|---:|---:|
| Update time | 34.02 ms | 34.24 ms |
| Samples/s | 58.79 | 58.42 |
| Effective positions/s | 1 569 | 1 559 |
| Peak allocated (MB) | 40.1 | 40.1 |

Neutral, as expected: this probe is a fixed-weight optimizer-execution check at
context 24 with the `sdpa` backend, so it never enters either rewritten NPU
operator. It is reported to show that nothing regressed.

## 5. 8-card production scaling (Node A)

Driver: `scripts/npu_gate/phase3_scaling_gate.py`, 8 × 910B3, fresh
`torch.distributed.run` subprocess per case, bf16, 2 steps, 64 anchors,
CP=8/DP=1; steady = second (warmed) update. Geometry and seeds are identical
to Phase 3.

### 5.1 Query-Exchange + frozen visual KV + 64 MiB overlap vs KV-Exchange

Phase 3 (before the fused operator) and the first Sprint 1 run still used the
256-row chunk. Both are shown so the effect of the operator and of the chunk
size can be separated:

| Visual rows | Phase 3 Query steady (s) | Sprint 1, chunk 256 Query (s) | Phase 3 KV (s) | Sprint 1, chunk 256 KV (s) |
|---:|---:|---:|---:|---:|
| 16 384 | 0.586 | 0.581 | 0.334 | 0.393 |
| 32 768 | 0.861 | 0.769 | 0.320 | 0.319 |
| 65 536 | 1.350 | 1.358 | 0.367 | 0.424 |
| 131 072 | 3.141 | 2.761 | 0.558 | 0.517 |
| 262 144 | — | 8.017 | — | 1.006 |

The 256-row chunk splits each rank's state into many autograd graphs, which
suppresses the gain from the fused backward and inflates the query arm at long
context. `sprint1_perf/node_a_scaling_after/` (all 14 cases `ok`,
`boundaries: []`; per-rank peak 23.25 GiB at 16K up to 51.0 GiB at 256K for the
query arm).

Tuned run with the shipped 16 384-row default
(`sprint1_perf/node_a_scaling_chunk16k/`):

| Visual rows | Query 256 (s) | Query 16 384 (s) | KV 256 (s) | KV 16 384 (s) | Query peak (GiB) |
|---:|---:|---:|---:|---:|---:|
| 16 384 | 0.581 | 0.593 | 0.393 | **0.301** | 23.25 |
| 32 768 | 0.769 | 0.789 | 0.319 | 0.318 | 23.30 |
| 65 536 | 1.358 | **1.333** | 0.424 | **0.411** | 25.10 |
| 131 072 | 2.761 | **2.724** | 0.517 | 0.548 | 33.72 |
| 262 144 | 8.017 | **6.039** | 1.006 | 1.035 | 51.00 |

All 14 cases `ok`, `boundaries: []`. The tuned chunk is essentially neutral
(±3%) at 16K–128K, improves the 64K/128K query arm slightly, and cuts the
256K query arm by **24.7%** (8.017 → 6.039 s) — the point where the number of
256-row autograd states starts to dominate. The KV arm improves 23% at 16K but
is 3–6% slower at 128K/256K. The 256K query arm peaks at 51.0 GiB of 61 GiB
per rank: that is the real HBM boundary at this geometry, and it still passes.

### 5.2 Mesh comparison (CP=8/DP=1 vs CP=4/DP=2)

Measured with the shipped 16 384-row chunk:

| Visual rows | Mesh | Query steady (s) | Peak/rank (GiB) | KV steady (s) | Peak/rank (GiB) |
|---:|---|---:|---:|---:|---:|
| 32 768 | CP=8 / DP=1 | 0.789 | 23.30 | 0.318 | 23.30 |
| 32 768 | CP=4 / DP=2 | 1.563 | 25.47 | 0.322 | 23.39 |
| 65 536 | CP=8 / DP=1 | 1.333 | 25.10 | 0.411 | 23.39 |
| 65 536 | CP=4 / DP=2 | 3.354 | 34.11 | 0.529 | 23.58 |

CP=8/DP=1 remains the right mesh: the half-world data-parallel group
re-replicates context state and is 2.0–2.5× slower with up to 9 GiB more peak.
Caveat recorded as measured: the 16 384-row chunk made the DP=2 arms slower
than the 256-row run (32K 1.455 → 1.563 s, 64K 2.829 → 3.354 s), so the tuned
default is a gain for CP=8/DP=1, which is the production mesh, not for DP=2.

### 5.3 HCCL equivalence (`hccl_training_gate.py`, 4 cards)

All comparisons pass with tighter margins than the Phase 2c envelope:

| Comparison | Loss rel. diff | Weight max abs diff | Limit |
|---|---:|---:|---|
| dense vs cp_query | 3.158e-5 | 7.367e-5 | loss 5e-4 / weight 3e-4 |
| cp_query vs kv | 2.968e-5 | 4.478e-5 | same |
| dp_query vs kv | 1.845e-5 | 7.072e-5 | same |
| frozen overlap vs frozen | 0.0 | 0.0 | same |
| NPU RNG resume | losses equal | state 4.944e-6 | 2e-4 |

`frozen_overlap_vs_frozen` is bit-identical: enabling the 64 MiB gradient
overlap does not perturb training. HCCL remains not bitwise reproducible
(2e-4 class), exactly as recorded in Phase 2c.

## 6. Tests

| Suite | Result |
|---|---|
| Local CPU suite (`veladraft-multifidelity` venv) | **1,780 passed, 99 skipped, 0 failed** (107.25 s) |
| Node B targeted NPU/core suite (`/opt/veladraft-env`, `npu:0`) | **166 passed, 55 non-NPU skipped, 0 failed** (29/29 new fused-attention cases pass; full `tests/` hits an unrelated `test_acceptance_path_fixtures` fork-after-`torch_npu` futex stall on ARM64) |
| Node B fusion probe | 10/10 checks pass, zero fallbacks |
| Node B HCCL gate | 5/5 comparisons pass |
| Node A scaling gate | 14/14 cases `ok`, `boundaries: []` |

`tests/test_npu_fused_attention.py` covers the fake kernel for BNSD and TND
forward/backward, including the real CANN per-sequence statistic layout,
bf16/fp16, GQA folding, dead-row masking and frozen K/V gradients being
exactly zero. The device gate in `_on_kernel_device` keeps the CPU fakes from
calling the real fused gradient, which is what unblocked the full NPU suite.

## 7. Boundaries and follow-ups

- The tri operator is 3.3–4.8× faster than Phase 3 but still 6.3–15.0× slower
  than dense SDPA at these small shapes (dense 2.2–8.2 ms vs fused 33–52 ms).
  Its value is launch-count and layout control; it is not a dense-attention
  throughput win.
- Tri peak HBM rose to 2.18 GB at context 8 192 because TND packing holds the
  full packed queries plus fused backward state. This is a deliberate
  launch-vs-memory trade-off, not a hidden fallback; a chunked variant can be
  reintroduced if a deployment cannot afford the peak.
- Visual fused qkv remains the weakest gain at 128K (1.38× vs chunked); the
  `dK_lse` correction needs one extra fused gradient call and one extra
  forward. Under `frozen_visual_kv` that cost disappears.
- The V2 training probe is neutral by construction (small `sdpa` geometry).
  The operator gains show up in the visual/tri paths, not in that probe.
- No push and no PR were made in this round.

## 8. Artifacts

All under `<shared-volume>/npu_v2/runs/sprint1_perf/`:

| Artifact | Contents |
|---|---|
| `fusion_probe_node_b.json` | real-API contract, 10 parity/fallback checks |
| `visual_sharding_after.json` / `.log` | visual fused vs chunked, 5 iterations |
| `tri_short_after.json`, `tri_mid_after.json`, `tri_long_after.json` | tri fused vs dense + parity |
| `v2_training_after/result.json` | optimizer-execution probe |
| `chunk_rows_sweep.json` / `.log` | world-1 chunk sweep |
| `chunk_rows_production.json` / `.log` | world-8 production chunk check |
| `hccl_gate_node_b4/` / `.log` | 4-card HCCL equivalence |
| `node_a_scaling_after/` / `.log` | 8-card scaling, chunk 256 |
| `node_a_scaling_chunk16k/` / `.log` | 8-card scaling, shipped 16K chunk |
| `pytest_node_b_full.log` | full Node B test log |

Before numbers: `reports/PHASE3_NPU_V2_BENCHMARK_REPORT.md` and
`<shared-volume>/npu_v2/runs/phase3/`.

## 9. Verdict

- Tri-attention: **158.6 / 158.8 / 168.4 ms → 33.3 / 33.3 / 51.7 ms**
  (4.8× / 4.8× / 3.3×), three launches, parity passed.
- Visual sharded fused forward+backward: backward **2.5–5.0× faster**; total
  time now **1.38–2.62× faster than chunked PyTorch** where Phase 3 was
  1.23–1.56× slower.
- Zero fallbacks on real hardware: `grad_fused_calls = 3`,
  `grad_fallback_calls = 0`, `tri_fallback_calls = 0` in every probe case;
  frozen visual K/V gradients exactly zero.
- 8-card production training passes at 16K–256K with `boundaries: []`; HCCL
  equivalence stays inside 7.4e-5 weight / 3.2e-5 loss.
- CPU/CUDA paths untouched: the new default and kernels are behind the NPU
  device resolution, and the full local CPU suite is green.

Sprint 2 (AGENTS.md four-table evaluation) is dispatched after review of this
report.
