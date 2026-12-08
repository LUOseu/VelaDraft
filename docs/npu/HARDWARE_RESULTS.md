# Ascend hardware results

Updated: 2026-12-07. V2 adds a second four-card container and production-scale
runs on the eight-card container; V1 two-card bring-up results follow in
section 2. Compact machine-readable results:
[phase3_2026-12-07_results.json](phase3_2026-12-07_results.json). Full
write-up: [Phase 3 report](../../reports/PHASE3_NPU_V2_BENCHMARK_REPORT.md).

## 1. V2 — 12×910B3 (2026-12-07)

Stack: CANN 9.0.0, torch 2.10.0+cpu, torch-npu 2.10.0, Transformers 5.12.1,
Python 3.10.12, `/opt/veladraft-env`. Node A: 8×910B3 (172.24.97.188);
Node B: 4×910B3 (172.24.74.66). Intra-node HCCS; 8-card 64 MiB all-reduce
measured 113.08 GB/s bus in Phase 2c.

### 1.1 Visual-sharded training and HCCL

Phase 2c equivalence (2 steps, BF16 draft + FP32 masters) passed at CP=4/DP=1
and CP=2/DP=2 on 4 cards, and CP=8/DP=1, CP=4/DP=2, CP=2/DP=4 on 8 cards:
loss relative difference ≤ 3.15e-5, weight max-abs ≤ 7.37e-5; frozen vs
frozen+64 MiB async bit-exact; `npu_rng` + `torch_rng` resume bitwise on
8 cards.

### 1.2 Production scaling (A1)

Geometry: hidden 4096, intermediate 12288, 5 layers, 32/8 heads, head_dim 128,
block 16, 64 anchors; 2 steps. Steady = warmed update; 12/12 cases ok, no OOM.

| Visual rows | Query-Frozen + 64 MiB overlap (s) | KV-Exchange (s) | KV speedup | Query peak (GiB) | KV peak (GiB) |
|---:|---:|---:|---:|---:|---:|
| 16K | 0.586 | 0.334 | 1.75× | 23.25 | 23.25 |
| 32K | 0.861 | 0.320 | 2.69× | 23.30 | 23.30 |
| 64K | 1.350 | 0.367 | 3.68× | 25.10 | 23.40 |
| 128K | 3.141 | 0.558 | 5.63× | 33.72 | 23.58 |

Async overlap counters per rank on the query arm (all contexts):
`overlapped_calls = 32`, `all_reduce_calls = 42`, max pack 32 MiB; the KV arm
has 0 overlapped and 58 all-reduce calls. Mesh comparison (query arm): 32K
CP8/DP1 0.861 s / 23.30 GiB vs CP4/DP2 1.695 s / 25.47 GiB; 64K 1.350 s /
25.10 GiB vs 2.990 s / 34.11 GiB.

### 1.3 Real Qwen3-VL-8B-Instruct Borrowed PAVB (A2)

48 real single-image rows, borrowed visual K/V at layers [17,25,33],
BF16 draft + FP32 masters.

| Stage | Measured |
|---|---|
| Capture (`npu:0`) | 0.196 s/sample mean; 72–1024 image tokens; 17.86 GB peak |
| 8-card HCCL train | 32 updates; loss 12.898→7.454 (min 6.929); 0.219 s steady; 15.3 GiB/rank |
| Export | 629 179 136 params; 2.52 GB safetensors; `attention_backend: sdpa` |
| CPU check (no torch_npu) | `torch_npu_imported: false`; [1,16,4096] finite; 9.234 s |

### 1.4 Operator benchmarks (Node B)

Tri attention (dense SDPA vs NPU-fused, parity atol=rtol=0.04): at context
256/2048/8192 the fused arm is 158.6/158.8/168.4 ms versus 2.15/2.67/8.32 ms
for dense, with lower peak HBM at mid/long (106.9 vs 342.0 MB; 202.2 vs
1228.4 MB). Parity max-abs output ≤ 7.8e-3.

Visual sharding BF16 (fused vs chunked PyTorch): forward 2.5–2.7× faster and
peak HBM 2.4–5.5× lower, but total forward+backward 1.24–1.56× slower because
the fused backward is 1.6–2.7× slower; 32K–128K, q and qkv gradients.

V2 offline training execution (lr=0 probe): 34.02 ms/update, 58.79 samples/s,
1569 effective positions/s, 40.1 MB peak on `npu:0`.

### 1.5 Speculative decode on real multimodal prompts (B2)

8 real validation prompts, 24 new tokens, exported A2 draft (block 8).
All arms 100% token-exact versus target-only greedy.

| Arm (topk-128 route) | Accepted/draft | Mean AL | Median wall | Peak increment |
|---|---:|---:|---:|---:|
| projected_kv | 16/1990 | 1.0526 | 1.935 s | 254.9 MB |
| borrowed_kv (0-KV) | 26/1924 | 1.0843 | 2.024 s | 254.9 MB |
| projected_budget | 10/2032 | 1.0345 | 1.927 s | 254.9 MB |

Sparse routing borrows 128 of 160–300 visual tokens in 0.120–0.194 s; full
borrow has 0 s route prep. Peak increments match within 8 KB, so 0-KV does
not reduce HBM at 8B; the low AL reflects a 32-step/48-sample draft.

### 1.6 Cross-node HCCL boundary (C1)

12-rank probe (8+4) with static torchrun and `HCCL_SOCKET_IFNAME=eth0`. TCP
rendezvous established, but the HCCL cross-server communicator never
completed. Attempt 1 was rejected for `HCCL_CONNECT_TIMEOUT=60` (valid
120–7200 s); attempts 2–3 with 300 s and 120 s hung in `init_process_group`
and were killed at the wall clock. Containers expose only `eth0` `/32`
(MTU 1480), `lo`, `tunl0`; `hns_0/1` RoCE ports are ACTIVE but `hns_2/3` are
DOWN and no hns netdev exists in the container. Intra-node 4/8-card HCCL is
independently green. Evidence: `runs/phase3/hccl12/hccl12_probe.json` and six
attempt logs.

### 1.7 V2 boundaries

Cross-node HCCL blocked; KV-Exchange wins at production geometry; fused
operator backward/throughput gaps; AL 1.03–1.14 is not convergence; 0-KV has
no HBM win at 8B; `flex_attention` is not CPU-checkable (use `sdpa`);
Qwen3.5/3.6-MoE remains NPU_UNVERIFIED.

## 2. V1 — Two-card bring-up (2026-10-20)

The supported single-process training pipeline was exercised on two Ascend
910B3 cards (64 GiB each), aarch64 Linux, driver 26.0.rc1, CANN 9.0.0 toolkit
and 910b ops, Python 3.10.14, torch/TorchNPU 2.10.0 and Transformers 5.12.1.
[Exact environment](evidence/2026-10-20/environment.json) · [install](INSTALL.md).

### Scope and results

The seven method runs below used `train_recipe: null`. They establish each
method's default objective only; they do not validate DSpark's
`upstream_dspark` or DFly's `upstream_two_stage` recipe. Their 32 query rows
and chunk size 32 execute one chunk, and all four-prompt evaluations accepted
zero draft tokens. Token-exact fallback therefore does not establish useful
draft acceptance or a multi-chunk memory benefit. The separate
[2026-10-21 reviewer follow-up](audit-2026-10-21/REPORT.md) records formal
recipe, natural-data, capacity and CUDA evidence with its own limits.

All seven methods used Qwen2.5-VL-3B-Instruct features from **real pretrained
teacher forwards on generated geometric images**. This is a plumbing/overfit
workload, not a natural-image task benchmark: 20 source rows, 16 train / 4 val,
image-grouped split; 48-token regeneration; 1024-token capture; two draft layers,
intermediate size 1024, block size 4, eight anchors, BF16 draft and FP32 masters.
The first DFlash run captured final hidden states so all methods could reuse
one compatible store. No feature tensors were invented in these real-target runs.

| Method | Optimizer steps | Final diagnostic loss | Peak training allocation (GB, decimal) | Sequential token-exact check |
|---|---:|---:|---:|---|
| dflare | 10 | 5.875 | 1.378 | 4/4 for init and trained |
| dflash | 10 | 6.65625 | 1.514 | 4/4 for init and trained |
| dflash2 | 10 | 9.68963 | 2.050 | 4/4 for init and trained |
| dfly | 10 | 7.28125 | 1.977 | 4/4 for init and trained |
| domino | 10 | 6.8125 | 1.760 | 4/4 for init and trained |
| dspark | 10 | 6.875 | 1.571 | 4/4 for init and trained |
| jetspec | 10 | 6.4068 | 1.514 | 4/4 for init and trained |

Loss objectives differ; this table is not a method ranking. Memory is the
training allocation with the target absent from offline training, not the total
memory required to load/capture the teacher. Evaluation used four held-out
prompts and at most 16 new tokens, checking both random-init and trained
checkpoints. Every method also exported successfully.
[Raw configurations, contracts, summaries, evaluations and export manifests](evidence/2026-10-20/real_runs.json).

Additional executed cases:

- DFlash: 20-step full prepare → regenerate → capture → train run, plus a
  **200-step** feature-reuse run. No NaN, no skipped supervision batches;
  mean loss over the first/last 20 steps **7.39375 → 2.328515625**. This small
  repeated-data result is not production convergence evidence.
- DFlash online: 10 steps with the frozen target resident on `npu:1`.
- Teacher/drafter split: target `npu:0`, draft `npu:1`, four train rows,
  10 online steps. Host cache: **6 hits / 4 misses / 0 evictions**.
- Target sharding: visual tower on `npu:0`, language model/head on `npu:1`,
  drafter on `npu:0`, four train rows and 10 online steps. The feature-source
  report records both target devices; cache counters are again 6 / 4 / 0.
  This is placement within one process, **not DDP or an HCCL benchmark**.
- Qwen3-VL-2B-Instruct and SmolVLM2-256M-Video-Instruct: DFlash BF16 offline
  training for 10 steps (four train rows), four-prompt init/final sequential
  token-exact evaluation, visual checks and export. This does not validate
  every method against these targets, nor Qwen3-VL-8B on NPU.
- A real NPU-trained DFlash export was copied to macOS and loaded/run on CPU
  with no `torch_npu` import. [Portable-export result](evidence/2026-10-20/portable_export.json).

### Operator, resume and continuity gates

- [H0](evidence/2026-10-20/H0.json): allocation, matrix multiplication/backward,
  RNG save/restore, memory accounting and SDPA.
- [H1](evidence/2026-10-20/H1.json): GQA, BF16 SDPA, mask equality and complete
  draft loss/parameter-gradient parity against CPU.
- [H2](evidence/2026-10-20/H2.json): seven real registered trainers on tiny
  deterministic synthetic features, ten updates, method-specific gradients,
  checkpoint continuation with bitwise model/master/optimizer/scheduler
  equality, and export/reload parity.
- [H3](evidence/2026-10-20/H3.json): 200 synthetic-feature steps, exact midpoint
  resume, per-checkpoint memory samples. Device allocation at checkpoints
  20–200 stayed at 425,472 bytes; host peak RSS rose about 1.5 MiB after the
  first sampled checkpoint. These tiny-shape observations do not establish
  memory stability for arbitrary workloads.
- [Optional fused attention](evidence/2026-10-20/fusion.json): real forward and
  backward, no fallback. Maximum absolute errors: output 1.19e-7, Q gradient
  7.45e-9, K/V gradient 2.24e-8. No fused-training speed claim.

The exact-resume harness enables deterministic algorithms. Without them,
DSpark/DFlash2 trainable lookup gradients showed bit-level differences on NPU;
ordinary CLI training retains PyTorch's default determinism policy. Do not
interpret this harness result as bitwise determinism for default BF16 runs.

### Hardware-discovered fixes

- Domino's native DynamicGRUV2 rejected FP32 weights. The NPU trainer now uses
  the existing differentiable GRU-cell equations over each block. Forward,
  input-gradient, parameter-gradient and complete trainer-loss parity are tested.
- SmolVLM's NPU bucketize rejected BF16. An instance-local vision embedding
  adaptation preserves BF16 coordinate rounding and performs bucketize in FP32;
  it preserves Accelerate hooks. Tile counts now come from the loaded model's
  geometry (64 for the tested 256M model, 81 for 2.2B).
- Fused attention passed an unsupported `return_softmax` keyword; removed it
  against the actual TorchNPU schema.
- Hardware acceptance scripts had CPU frozen-head/batch placement errors,
  incorrect GQA reference setup and incorrect KV-gradient reference aggregation.
- NPU presets could omit consumed target layers and truncate the image/prompt
  before any supervised response; layer routing is now model-derived and the
  context budget is 1024. Explicit `--images-dir` overrides preset defaults.
- Event timers now bind both boundaries to the selected device. Evaluation
  synchronizes target/speculative wall timers consistently.
- Step overrides now reach the effective manifest; requested unexecuted phases
  cannot produce a passing aggregate; exported smoke metadata uses actual steps,
  losses and histories instead of placeholder values.

### Reproduce

After [installing the tested environment](INSTALL.md), the generic hardware
commands are in [HARDWARE_BRINGUP.md](HARDWARE_BRINGUP.md). To reproduce the
image workload, generate the 20 source rows with `write_demo_source`, or supply
an existing JSONL/image directory. The initial capture must store final hidden
states for JetSpec and recipe losses:

```bash
python -c 'from vlm_dflash.demo import write_demo_source; write_demo_source("runs/npu/image-data", 20)'
vlm-dflash train --preset npu-dflash-smoke --target "$VLM_DFLASH_TARGET"   --dataset runs/npu/image-data/demo_source/pool.jsonl   --images-dir runs/npu/image-data/demo_source/images   --steps 20 --run-dir runs/npu/real-dflash --set capture.store_final_hidden=true
vlm-dflash train --preset npu-dspark-smoke --target "$VLM_DFLASH_TARGET"   --dataset runs/npu/image-data/demo_source/pool.jsonl   --images-dir runs/npu/image-data/demo_source/images   --features runs/npu/real-dflash/features --steps 10   --run-dir runs/npu/real-dspark --set capture.store_final_hidden=true
vlm-dflash eval runs/npu/real-dspark --num-prompts 4 --max-new-tokens 16
vlm-dflash export runs/npu/real-dspark
```

Use each method's NPU preset for the remaining methods. The
[executed command records](evidence/2026-10-20/commands.json) and full effective
configs in `real_runs.json` preserve device choices, limits and overrides.
Evidence sanitization replaces local absolute path prefixes only; numeric
results are unchanged. H0-H3 text logs and training JSONL histories accompany
these JSON files. [Deployed source hashes](evidence/2026-10-20/source_hashes.json)
were checked against all 93 corresponding local Python files.

Local validation: **738 passed, 6 model-dependent skips** in the full suite;
**137 passed without skips** in the fail-closed NPU CPU suite. Wheel build,
packaged resources and documentation are checked separately.
[Machine-readable CPU results](evidence/2026-10-20/cpu_validation.json).

Not validated: full-weight Qwen3.5/3.6-MoE, CUDA hardware regression in this
session, multi-node/DDP/HCCL, production-scale convergence and matched
GPU/NPU performance. The hybrid-MoE speculative-evaluation guard remains.
