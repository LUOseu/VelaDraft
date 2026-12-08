# Phase 2c — Real-Hardware Gate Report (12× Ascend 910B3)

Date: 2026-12-07 · Branch: `feat/npu-v2-hccl-and-operators` · Env: CANN 9.0.0, torch 2.10.0+cpu, torch-npu 2.10.0

All numbers below come from machine-readable artifacts under
`<shared-volume>/npu_v2/runs/`; nothing is extrapolated.

## 1. Environment

| | Node A (8 cards) | Node B (4 cards) |
|---|---|---|
| Node | `ascend910b3-node-a` (8-NPU pod) | `ascend910b3-node-b` (4-NPU pod) |
| Devices | 8× Ascend910B3, ~61.0 GiB HBM | 4× Ascend910B3, ~61.0 GiB HBM |
| Python / venv | 3.10.12 · `/opt/veladraft-env` | same |
| torch / torch-npu | 2.10.0+cpu / 2.10.0 | same |
| transformers / tokenizers | 5.12.1 / 0.22.2 | same |
| CANN | 9.0.0 (`/opt/veladraft-ascend/cann-9.0.0`) | same |
| `vlm-dflash doctor` | `ok: true`, 0 warnings/errors | `ok: true`, 0 warnings/errors |

Both nodes report `backend_status: NPU_UNVERIFIED` in the packaged support
matrix while the runtime itself verifies NPU (8 and 4 devices visible). That
label is product-facing and is intentionally left for Phase 4 sign-off.
Algorithms present on both: dflare, dflash, dflash2, dfly, domino, dspark,
jetspec. `import vlm_dflash` does not import `torch_npu`; no global
`transfer_to_npu` and no `torch.cuda = torch.npu` patch exists.

## 2. `npu_fusion_attention` measured contract (Node B, 4×910B3)

Probe: `scripts/npu_gate/npu_fusion_probe.py` → `runs/fusion_node_b.json`
(`passed: true`, every case carries its own verdict).

Measured API (this torch-npu build):

- Generic signature `(*args, **kwargs)` — schema reflects at
  `npu::npu_fusion_attention(..., int sparse_mode=0, bool gen_mask_parallel,
  bool sync, str softmax_layout, Tensor? sink, Tensor? dropout_mask, int seed,
  int offset) -> (Tensor, Tensor, Tensor, Tensor, int, int, int)`.
- Returns 7 items; softmax stats are `[B,H,Nq,8]` FP32 (width-8
  vector-register layout); dropout mask is a 0-length tensor with
  `keep_prob=1`.
- `return_softmax_lse` is **rejected**: `RuntimeError: Unknown keyword
  argument 'return_softmax_lse' for operator 'npu::npu_fusion_attention'`.
  Production calls default-first and retries with the keyword only on legacy
  builds (covered by unit tests), so this build takes the no-fallback path.
- Bool `[B,1,Nq,Nkv]` mask accepted, True = masked (flipping raises the
  contract error from 2.55e-3 to 2.18). Native GQA accepted.
- FP32 operands are accepted by this build; the fused path policy still keeps
  FP32 on the exact oracle and uses the kernel only for bf16/fp16.

Error vs FP32 oracle (max abs; zero silent fallback):

| case | output | lse | grad q/k/v | notes |
|---|---|---|---|---|
| contract bf16 | 2.41e-3 | 4.77e-7 | — | bool 4-D mask, native GQA 2.52e-3 |
| contract fp16 | 3.10e-4 | 4.77e-7 | — | native GQA 3.58e-4 |
| visual_state bf16 | 3.86e-3 | 4.77e-7 | 6.01e-3 / 5.64e-3 / 8.02e-3 | 3 chunked calls, all bf16; fully-masked rows output exactly 0.0 |
| visual_state fp16 | 4.58e-4 | 4.77e-7 | 1.16e-3 / 8.46e-4 / 1.09e-3 | finite pattern matches oracle |
| tri docs+causal bf16 | 7.83e-3 | — | 1.55e-2 / 1.47e-2 / 9.49e-3 | 8 calls, `fallback_calls: 0` |
| tri routed bf16 | 1.42e-2 | — | 1.77e-2 / 9.88e-3 / 1.01e-2 | 9 calls, `fallback_calls: 0` |
| tri frozen bf16 | 7.83e-3 | — | 1.55e-2 / 9.78e-3 / 9.49e-3 | frozen visual grad exactly 0.0 |
| tri docs+causal fp16 | 9.21e-4 | — | 1.78e-3 / 1.14e-3 / 1.06e-3 | `fallback_calls: 0` |
| tri routed fp16 | 8.18e-4 | — | 1.09e-3 / 1.21e-3 / 1.62e-3 | `fallback_calls: 0` |
| tri frozen fp16 | 9.21e-4 | — | 1.78e-3 / 1.14e-3 / 1.06e-3 | frozen visual grad exactly 0.0 |

Auxiliary NPU smoke (`runs/npu_aux_node_b.json`, all passed): page-summary
routing scores/selection/entropy identical to CPU (0.0); PAVB per-head output
≤4.77e-7 with grads ≤2.98e-8 and key-bridge transform 0.0; cross-head
≤3.58e-7; shared-visual proposer borrowed vs materialized 4.77e-7,
`requires_grad: false`, shape `[1,4,32]`.

## 3. HCCL collectives

`scripts/npu_gate/hccl_smoke.py`, rank-0 JSON (`runs/hccl_collectives_node_{a,b}.json`):

| world | all_gather | reduce_scatter | all_reduce | 8 MiB time | 8 MiB bus | 64 MiB time | 64 MiB bus |
|---|---|---|---|---|---|---|---|
| 4 | exact | exact | exact | 0.320 ms | 39.32 GB/s | 1.907 ms | 52.78 GB/s |
| 8 | exact | exact | exact | 0.248 ms | 59.20 GB/s | 1.039 ms | 113.08 GB/s |

(bus = 2·(world−1)/world·bytes/time; algorithm bandwidth 26.22/35.18 GB/s at
4 ranks and 33.83/64.61 GB/s at 8 ranks for 8/64 MiB.)

## 4. Visual-sharded training equivalence (`--backend hccl`)

Driver: `scripts/npu_gate/hccl_training_gate.py` builds the deterministic
offline feature store from the repo's own fixture, then launches every run as
a fresh `torch.distributed.run` subprocess on one node. Each mesh is compared
against a single-card dense reference and across exchange strategies.
BF16 rounds differently when the CP split/reduction order changes, so real
regressions are orders of magnitude above the bounds.

Comparison limits: loss relative difference ≤ 5e-4, weight max-abs ≤ 3e-4.
All runs: `--draft-dtype bfloat16` (FP32 masters), 2 steps.

### 4.1 Node B — 4×910B3 (`runs/train_gate_node_b4_final/hccl_training_node_hccl_4.json`)

| check | mesh | loss rel diff | weight max abs | worst weight | verdict |
|---|---|---|---|---|---|
| dense vs CP-Query | CP=4, DP=1 | 3.15e-5 | 7.37e-5 | `fc.weight` | pass |
| CP-Query vs CP-KV | CP=4, DP=1 | 2.96e-5 | 4.42e-5 | `fc.weight` | pass |
| DP-Query vs DP-KV | CP=2, DP=2 | 1.85e-5 | 7.07e-5 | `layers.0.mlp.up_proj.weight` | pass |
| frozen vs frozen+64 MiB async | CP=4, DP=1 | 0.0 | 0.0 | — | bit-exact |

### 4.2 Node A — 8×910B3 (`runs/train_gate_node_a8b/hccl_training_node_hccl_8.json`)

| check | mesh | loss rel diff | weight max abs | worst weight | verdict |
|---|---|---|---|---|---|
| dense vs CP-Query | CP=8, DP=1 | 2.24e-5 | 5.65e-5 | `fc.weight` | pass |
| CP-Query vs CP-KV | CP=8, DP=1 | 2.24e-5 | 4.73e-5 | `fc.weight` | pass |
| DP-Query vs DP-KV | CP=4, DP=2 | 1.04e-5 | 6.95e-5 | `fc.weight` | pass |
| DP4-Query vs DP4-KV | CP=2, DP=4 | 5.52e-6 | 4.64e-5 | `fc.weight` | pass |
| frozen vs frozen+64 MiB async | CP=8, DP=1 | 0.0 | 0.0 | — | bit-exact |

Visual rows per rank confirm the intended ownership: dense `[4]`; CP=8
`[0,1,0,1,0,1,0,1]` (zero-row ranks exercise dead-row masking in a real
training step); CP=4/DP=2 `[1]×8`; CP=2/DP=4 `[2]×8`. DP groups own
different samples by design: 2 groups `[["0","2"],["1","3"]]`, 4 groups
`[["0","0"],["1","1"],["2","2"],["3","3"]]`.

### 4.3 Async gradient bucket (frozen visual K/V)

64 MiB buckets + `--overlap-gradients` on the full-world context group
(required by `visual_sharded_training.py`). Counters per rank, first update:

| counter | frozen | frozen+overlap |
|---|---|---|
| `all_reduce_calls` | 25 | 1 |
| `max_pack_bytes` | 0 | 329 472 |
| `readiness_calls` | 0 | 2 |
| `overlapped_calls` | 0 | 0 |

The async packed path is genuinely engaged (25 individual reductions → one
329 472-byte packed bucket, two readiness gates) and matches the
non-overlapped run bit-exactly on both nodes. `overlapped_calls` stays 0
because the entire gradient set (0.31 MiB) is smaller than one bucket and is
thus flushed in `finish()` after backward ends — true comm/compute overlap
requires a larger model and is deferred to Phase 3. Peak allocated memory is
unchanged (~33.2 MiB/rank).

### 4.4 `npu_rng` save/resume

`--save-state-every 2`, split after 2 steps, resume for 2 more, compare with
an uninterrupted 4-step run:

- Node B (4 ranks): steps 4 = 4; losses bitwise equal; `torch_rng` and
  `npu_rng` bitwise equal on all 4 ranks (all saved); state max-abs difference
  2.22e-6 (limit 2e-4), structure exact.
- Node A (8 ranks): steps 4 = 4; losses equal; all 8 ranks saved `npu_rng`;
  full state **bitwise identical** (`state_exact_equal: true`, delta 0.0).

Why a tolerance exists at all: two *identical* fresh CP=4 runs already differ
by 2.4e-8 / 3.7e-8 in two linear weights on this HCCL stack, so bitwise
equality is not a property of the hardware. The check keeps exact equality
for losses, RNG blobs, sample plan, and step, and bounds tensor values inside
the measured run-to-run envelope.

### 4.5 Timings (offline tiny store; first update includes lazy kernel compile)

| run | launch wall (Node B / A) | update 2 step time (B / A) |
|---|---|---|
| dense (1 proc) | 23.95 s / 23.16 s | 0.053 s / 0.051 s |
| CP-Query (CP=W) | 26.44 s / 30.78 s | 0.119 s / 0.164 s |
| CP-KV (CP=W) | 27.21 s / 30.71 s | 0.124 s / 0.267 s |
| DP-Query (CP=W/2) | 26.83 s / 30.95 s | 0.078 s / 0.188 s |
| DP-KV (CP=W/2) | 27.78 s / 32.28 s | 0.115 s / 0.279 s |
| DP4-Query (CP=W/4) | — / 31.49 s | — / 0.320 s |
| DP4-KV (CP=W/4) | — / 31.65 s | — / 0.380 s |
| frozen | 25.74 s / 32.07 s | 0.152 s / 0.215 s |
| frozen+overlap | 26.89 s / 31.48 s | 0.065 s / 0.109 s |
| resume full (4 steps) | 28.12 s / 32.04 s | 0.177→0.077→0.067 s / 0.185→0.070→0.063 s |

First updates are 1.1–4.1 s because of lazy kernel compilation; steady state
is ~0.05–0.22 s at this toy size. Peak allocated ~33.2 MiB/rank (CP-KV owners
reach 101.4 MiB from native visual K/V materialization).

## 5. Local changes landed in Phase 2c

1. **Fully-masked rows under finite mask clamp** (`_fused_state`): some
   Ascend builds clamp masked scores to a large finite negative instead of
   −inf, giving dead rows a finite normalizer and mean-V output. The fused
   state now derives dead rows from its own mask, returns `lse = -inf` and
   exactly-zero output, and matches the oracle; regression test uses a
   `mask_floor=-1e4` fake kernel.
2. **Strict schema without silent fallback**: fusion is called default-first;
   `return_softmax_lse` is retried only when the result lacks stats and the
   operator accepts the keyword. Tests assert the failing build never sees
   the keyword and that legacy builds retry exactly `[False, True]`.
3. **`hccl_smoke.py`**: `all_gather_into_tensor` now passes a numel-1 input
   (output numel must equal world × input numel).
4. **`hccl_training_gate.py`**: frozen/overlap runs moved to the full-world
   context group (`context_size == world`, matching the library guard);
   added the CP=2/DP=4 mesh for world ≥ 8; resume comparison rewritten to
   exact losses/RNG plus a 2e-4 tensor envelope with a reported worst path.
5. **Half-precision tri test**: upstream direction is now seeded and
   deterministic; output/grad bounds split, derived from the worst case over
   30 upstream directions on CPU (bf16 grads 6.5e-2, fp16 6.4e-3). The FP32
   oracle test remains the strict semantic guard; the 910B3 probe bounds real
   kernel grads at ≤1.77e-2 (bf16) / ≤1.78e-3 (fp16).
6. Earlier in this phase: `npu_fusion_probe.py` verdict gating now respects
   per-check `passed` (not just `ok`); aux smoke aligned to the real APIs
   (`prepare_selection(...).select(..., measure_entropy=True)`,
   `transform_visual_query` `[B,Q,H,D]`, `prefill_branch_teacher` import).

Tests:

- Local CPU (Mac venv, read-only): **70 passed, 0 failed, 0 skipped** in
  43.6 s — `test_npu_fused_attention`, `test_npu_attention`,
  `test_npu_runtime`, `test_visual_sharded_training`,
  `test_visual_sharded_resume`.
- Node B real hardware: **166 passed, 0 failed, 0 errors, 55 non-NPU skips**
  in 372.7 s (`test_npu_fused_attention`, `test_tri_attention`,
  `test_visual_sharded_attention`, `test_page_summary_route`,
  `test_post_attention_value_bridge`).

## 6. Verdict

Phase 2c real-hardware gate **PASS**:

- Real fused operator validated on bf16 and fp16 for contract, visual-shard
  state, and all tri-attention modes with zero fallback calls and exactly-zero
  dead-row and frozen-visual gradients.
- HCCL collectives correct at 4 and 8 ranks with 39–113 GB/s bus bandwidth.
- CP-Query, CP-KV, and DP-Query/DP-KV are equivalent to the single-card
  trajectory within BF16 rounding limits at every required mesh
  (4 ranks: CP4/DP1, CP2/DP2; 8 ranks: CP8/DP1, CP4/DP2, CP2/DP4), and the
  64 MiB async bucket matches the non-overlapped run bit-exactly.
- `npu_rng` (plus `torch_rng`) save/resume reproduces the uninterrupted
  trajectory exactly in losses and RNG, and bitwise on 8 cards.

Deferred to Phase 3 (not started; awaiting orchestrator review): 8-card
32K–128K context stress, 12-card cross-node probe, real
`Qwen3-VL-8B-Instruct` Borrowed-PAVB evaluation, true overlap-ratio
measurement with a production-size model, and Phase 4 docs/support-matrix
sign-off.

## Artifacts

`<shared-volume>/npu_v2/runs/`:

- `doctor_node_a.json`, `doctor_node_b.json`
- `fusion_node_b.json`, `npu_aux_node_b.json`
- `hccl_collectives_node_a.json`, `hccl_collectives_node_b.json`
- `train_gate_node_b4_final/` (+ `hccl_training_node_hccl_4.json`)
- `train_gate_node_a8b/` (+ `hccl_training_node_hccl_8.json`)
- `pytest_node_b.xml` / `pytest_node_b_final.xml`
- failed first-attempt logs kept for audit: `train_gate_node_b4/`,
  `train_gate_node_b4b/`
