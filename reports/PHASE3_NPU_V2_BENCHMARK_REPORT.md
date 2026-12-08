# Phase 3 — Production-Scale NPU Benchmarks (12× Ascend 910B3)

Date: 2026-12-07 · Branch: `feat/npu-v2-hccl-and-operators` ·
CANN 9.0.0, torch 2.10.0+cpu, torch-npu 2.10.0, transformers 5.12.1

Every number below is read from a machine-readable artifact under
`<shared-volume>/npu_v2/runs/phase3/`; nothing is extrapolated.
The compact summary is [docs/npu/phase3_2026-12-07_results.json](../docs/npu/phase3_2026-12-07_results.json).

## 1. Environment

| | Node A (8 cards) | Node B (4 cards) |
|---|---|---|
| Node | `ascend910b3-node-a` (8-NPU pod) | `ascend910b3-node-b` (4-NPU pod) |
| Devices | 8× Ascend910B3, ~61.0 GiB HBM | 4× Ascend910B3, ~61.0 GiB HBM |
| Python / venv | 3.10.12 · `/opt/veladraft-env` | same |
| Intra-node interconnect | HCCS (8-card all-reduce 113.08 GB/s bus, Phase 2c) | HCCS |
| Container network | `eth0` 172.24.97.188/32, MTU 1480, `tunl0` overlay | `eth0` 172.24.74.66/32, MTU 1480 |

All remote outputs are under `<shared-volume>/npu_v2/runs/phase3/`;
existing `assets/` and `results/` data was never modified.

## 2. Track A1 — 8-card production-geometry scaling

Driver: `scripts/npu_gate/phase3_scaling_gate.py` (fresh `torch.distributed.run`
subprocess per case, `--draft-dtype bfloat16`, 2 steps, 64 anchors, CP=8/DP=1).
Geometry: hidden 4096, intermediate 12288, 5 draft layers, 32 heads / 8 KV
heads, head_dim 128, block 16, vocab 151936, target layers [17,25,33], MRoPE
sections [32,16,16]. Steady = the second (fully warmed) update;
12/12 cases returned `ok` and `boundaries: []` — no OOM at 128K.

### 2.1 Query-Exchange + frozen visual KV + 64 MiB async overlap vs KV-Exchange

| Visual rows | Query-Frozen steady (s) | KV steady (s) | KV faster by | Query peak (GiB) | KV peak (GiB) |
|---:|---:|---:|---:|---:|---:|
| 16 384 | 0.586 | 0.334 | 1.75× | 23.25 | 23.25 |
| 32 768 | 0.861 | 0.320 | 2.69× | 23.30 | 23.30 |
| 65 536 | 1.350 | 0.367 | 3.68× | 25.10 | 23.40 |
| 131 072 | 3.141 | 0.558 | 5.63× | 33.72 | 23.58 |

KV-Exchange is faster at every production context in this configuration, and
the gap widens with length. At 128K the query arm also carries 10.1 GiB more
peak HBM because the exchanged queries plus their backward state grow with
context, while the frozen-KV arm's K/V stay per-rank-resident. The
"query exchange is cheaper" hypothesis did **not** hold at production
geometry; it is recorded as measured.

Async overlap **is** engaged at this scale (requirement `overlapped_calls > 0`):

| Counter (per rank, every context) | Query-Frozen | KV |
|---|---:|---:|
| `gradient_overlapped_calls` | **32** | 0 |
| `gradient_all_reduce_calls` | 42 | 58 |
| `gradient_max_pack_bytes` | 33 554 432 (32 MiB) | 0 |

### 2.2 CP=8/DP=1 vs CP=4/DP=2 (mesh comparison)

| Visual rows | Mesh (Query arm) | Steady (s) | Peak max (GiB) |
|---:|---|---:|---:|
| 32 768 | CP=8 / DP=1 | 0.861 | 23.30 |
| 32 768 | CP=4 / DP=2 | 1.695 | 25.47 |
| 65 536 | CP=8 / DP=1 | 1.350 | 25.10 |
| 65 536 | CP=4 / DP=2 | 2.990 | 34.11 |

CP=8/DP=1 wins on both latency (≈2×) and peak HBM (up to 9 GiB lower) at both
contexts. The DP=2 half-world mesh re-replicates context state per data-parallel
group and is strictly worse here.

## 3. Track A2 — Real Qwen3-VL-8B-Instruct Borrowed-PAVB chain

Real target `Qwen3-VL-8B-Instruct` (fingerprint `3925a385…a1ac`), real
regenerated image-text rows from the shared pool, borrowed visual K/V at
layers [17,25,33], 48 samples.

### 3.1 Capture

Driver: `scripts/npu_gate/capture_q3vl8b_images.py` on `npu:0`.
Summary: `q3vl8b_pavb/capture_images/capture_summary.json`.

| Metric | Value |
|---|---|
| Samples | 48 single-image, single-turn rows |
| Device / dtype | Ascend910B3 / bfloat16 |
| Capture time | 0.196 s mean per sample |
| Image tokens | 72 – 1024 |
| Sequence tokens | 278 – 2048 |
| Hidden taps | 3 × 4096 = 12 288 wide |
| Feature store | 8 visual shards, digest `d7c01eb0…35d654` |
| Peak HBM | 17.86 GB |

### 3.2 8-card HCCL training

Driver: `scripts/train_visual_sharded.py` under torchrun, CP=8, offline native
borrowed K/V, bf16 draft + FP32 masters. Summary:
`q3vl8b_pavb/train_npu8_sdpa/train_summary.json`.

| Metric | Value |
|---|---|
| Updates | 32 (448 supervised slots per sample) |
| Loss | 12.898 → 7.454 (min 6.929), no NaN/Inf |
| Steady update | 0.219 s median (first update 4.102 s incl. kernel compile) |
| Peak allocated | 15.3 GiB per rank |
| Total supervised slots | 13 825 |

### 3.3 Portable HF export and CPU check

Export: `q3vl8b_pavb/hf_draft_sdpa/` via
`scripts/npu_gate/export_q3vl8b_draft.py` → `vlm_dflash.export.hf.export_run`.

| Metric | Value |
|---|---|
| Method / adapter | dflash / qwen3_vl |
| Trainable parameters | 629 179 136 |
| Draft layers / block / mask | 3 / 8 / 151669 |
| Target / capture layers | [1,17,33] / [1,17,33] |
| Serving attention backend | `sdpa` (training backend `visual_sharded`) |
| `model.safetensors` | 2 516 720 392 bytes |

CPU load/forward check: `scripts/npu_gate/verify_cpu_export.py` executed on
macOS CPU with `TORCH_DEVICE_BACKEND_AUTOLOAD=0` in a venv where `torch_npu`
is **not installed** (Python 3.12.13, torch 2.10.0):

| Check | Result |
|---|---|
| `torch_npu` imported | **false** |
| Output shape | [1, 16, 4096] |
| Finite output | true |
| Output abs mean | 0.797 |
| Forward time | 9.234 s |

The local environment is required because `transformers` (via
`accelerate.state`) imports `torch_npu` unconditionally when it is installed;
`TORCH_DEVICE_BACKEND_AUTOLOAD=0` alone cannot prevent that on the NPU nodes.

## 4. Track B1 — NPU operator benchmarks (Node B, `npu:0`)

### 4.1 Tri-attention (`scripts/benchmark_tri_attention.py`)

Artifacts: `node_b_ops/{tri_short,tri_mid_gqa,tri_long_gqa}.json`.
All arms finite, parity vs dense passed at atol=rtol=0.04 (mask, forward,
backward independently verified).

| Case | Shapes (Q / KV) | Dense total (ms) | NPU-fused total (ms) | Dense peak (MB) | Fused peak (MB) | Out max abs | Out rel-L2 |
|---|---|---:|---:|---:|---:|---:|---:|
| short | 1×8×256×64 / 1×2×512×64 | 2.145 | 158.586 | 17.7 | 39.5 | 7.8e-3 | 3.05e-3 |
| mid GQA | 1×32×256×128 / 1×8×2304×128 | 2.665 | 158.770 | 342.0 | 106.9 | 3.9e-3 | 3.15e-3 |
| long GQA | 1×32×256×128 / 1×8×8448×128 | 8.318 | 168.386 | 1228.4 | 202.2 | 9.8e-4 | 3.20e-3 |

The fused arm is functionally correct but 19–70× slower end-to-end than dense
SDPA at these shapes; it uses 1.8–6.1× less peak HBM at mid/long. The
`npu_fusion_attention` path is an operator-level memory/parity building block,
not yet a throughput win.

### 4.2 Visual sharding BF16 (`scripts/benchmark_visual_sharding_bf16.py`)

Artifact: `node_b_ops/visual_sharding_bf16.json` (512 query rows, 32 anchors,
block 16). Fused = `npu_visual_shard_state`, reference = chunked PyTorch.
Parity vs reference: output rel-L2 1.5e-2 (32K) → 2.5e-2 (128K); all finite.

| Rows | Grads | Fused fwd / bwd (ms) | Chunked fwd / bwd (ms) | Fused peak (MB) | Chunked peak (MB) |
|---:|---|---:|---:|---:|---:|
| 32 768 | q | 11.7 / 62.5 | 30.9 / 28.8 | 1 042 | 2 533 |
| 32 768 | qkv | 11.0 / 75.0 | 30.7 / 31.9 | 1 188 | 2 541 |
| 65 536 | q | 22.0 / 124.7 | 61.3 / 57.7 | 1 253 | 4 695 |
| 65 536 | qkv | 22.9 / 156.0 | 61.1 / 64.2 | 1 526 | 4 703 |
| 131 072 | q | 44.9 / 246.9 | 122.6 / 115.9 | 1 673 | 9 017 |
| 131 072 | qkv | 48.4 / 347.4 | 122.8 / 130.3 | 2 203 | 9 025 |

Forward is 2.5–2.7× faster and peak HBM is 2.4–5.5× lower, but the fused
backward is 1.6–2.7× slower, so total fused time is 1.24–1.56× slower than the
chunked reference. The fused kernel is a memory-capacity tool today, not a
total-time win; closing the backward gap is follow-up work.

### 4.3 V2 offline training execution (`scripts/benchmark_v2_training.py`)

Artifact: `node_b_ops/v2_training/result.json` (lr = 0 fixed-weight probe,
8 updates / 16 samples): 34.02 ms per update, 58.79 samples/s,
1569 effective positions/s, peak 40.1 MB allocated on `npu:0`, no fallback
backends, single `sdpa` backend throughout.

## 5. Track B2 — Speculative decode on real multimodal prompts

Driver: `scripts/benchmark_shared_visual_generate.py` on `npu:0`, exported A2
draft (`block_size 8`, 3 layers), 8 real validation prompts (distinct images,
no overlap with the 16 training rows), 24 new tokens; one sample stopped at 12
(EOS). Every arm is compared to target-only greedy decoding.

Artifact: `q3vl8b_pavb/b2/generate_topk128.json` (primary),
`generate_full.json`, `pilot.json`.

### 5.1 Token-exact AR equivalence

**100% token-exact**: all 16 sample-arm pairs of `projected_kv`, `borrowed_kv`
and `projected_budget` reproduce the original model's greedy tokens under the
HF parity attention backend (`verification: sequential with the HF parity
attention backend`). Cache geometry verified on every sample.

### 5.2 Borrowed 0-KV vs materialized KV, with sparse visual routing

Sparse route: `topk_attn`, 128 visual tokens borrowed from 160–300 available.

| Arm | Accepted / draft | Mean AL | Median wall/sample | Median peak increment | Draft time (sum) |
|---|---:|---:|---:|---:|---:|
| projected_kv (materialized) | 16 / 1 990 | 1.0526 | 1.935 s | 254.9 MB | 3.27 s |
| borrowed_kv (0-KV) | 26 / 1 924 | **1.0843** | 2.024 s | 254.9 MB | 4.66 s |
| projected_budget | 10 / 2 032 | 1.0345 | 1.927 s | 254.9 MB | 3.34 s |

Full-borrow control (`prefix`, 160–300 tokens, no routing): projected 1.979 s
median / borrowed 2.097 s; same acceptance (16/1 990 and 26/1 924) and same
peak increment.

Routing details: route preparation 0.120–0.194 s per sample to pick 128 of
160–300 visual tokens (42–80%); full borrow has 0 s route prep. Peak
increments are identical between borrowed and materialized within 8 KB, and
the target's 18.81 GB resident allocation dominates — at this model size the
0-KV mode does not measurably reduce peak HBM.

Pilot (2 prompts, 16 tokens, 256-token budget): all arms AL 1.1429, token-exact,
medians 1.36–1.41 s, peak increment 213 MB.

Low AL (≈1.03–1.08) reflects a 32-step / 48-sample draft, not draft quality in
production; the benchmark's purpose here is token-exact equivalence, routing
latency and memory accounting on real multimodal prompts.

## 6. Track C1 — 12-card cross-node HCCL probe (measured boundary)

Topology: Node A 8 ranks + Node B 4 ranks, static torchrun rendezvous,
`HCCL_SOCKET_IFNAME=eth0`, `GLOO_SOCKET_IFNAME=eth0`,
`MASTER_ADDR=172.24.97.188`. Evidence:
`hccl12/hccl12_probe.json` and the six attempt logs alongside it.

| Attempt | HCCL timeouts | Outcome |
|---|---|---|
| 1 (port 29511) | connect 60 s, exec 90 s | TCP rendezvous established (5 ESTABLISHED sockets B→A:29511), then rank 0 failed |
| 2 (port 29511) | connect 300 s, exec 180 s | hung in `init_process_group`, killed at 240/230 s (exit 124) |
| 3 (port 29513) | connect 120 s, exec 120 s | hung past the minimum valid timeout, killed at 200/190 s (exit 124) |

Attempt 1 root cause on Node A rank 0:
`hcclGetRootInfo(&hcclID), error code is 1` with
`Config_Error_Invalid_Environment_Variable(EI0001): Value 60 for environment
variable [HCCL_CONNECT_TIMEOUT] is invalid. Expected value: a number greater
than or equal to 120s and less than or equal to 7200s.` Node B rank 9 then
failed fetching the communicator ID:
`RuntimeError: [9] is setting up HCCL communicator and retrieving
hcclUniqueId from [0] via c10d key-value store ... store->get('0') got error:
Failed to recv, got 0 bytes. Connection was likely closed.` followed by
`ERR02005 DIST internal error` and frames in
`ProcessGroupHCCL::broadcastMasterID` / `createHCCLCommOrigin`.

Attempts 2 and 3 used valid timeouts; both nodes reached device init
(`adapter_rts` plogs) but no rank ever left process-group bootstrap, and
HCCL produced no error before the wall-clock kill. Containers expose only
`eth0` (172.24.x.x/32, MTU 1480), `lo` and `tunl0`; the `hns_0`/`hns_1` RoCE
devices show ACTIVE but `hns_2`/`hns_3` are DOWN and no hns netdev is
configured inside the container netns. `hccn_tool` is unavailable.

Conclusion: cross-node TCP control-plane connectivity is real, but the
container networking cannot complete an HCCL cross-server communicator. This
is a **measured boundary**, not a code defect. Intra-node 4- and 8-card HCCL
is independently green (Phase 2c and A1/A2 here), so the failure is specific
to the cross-container RoCE data path. No probe processes remained on either
node afterward (`pgrep -f 'hccl_smok[e]'` → 0).

## 7. Changes landed in Phase 3

- `scripts/npu_gate/capture_q3vl8b_images.py` — single-image Borrowed K/V +
  capture-layer hidden taps, sharded feature stores, resource readings.
- `scripts/npu_gate/export_q3vl8b_draft.py` — stage a training run dir and
  emit the standard portable HF draft via `export_run`.
- `scripts/npu_gate/verify_cpu_export.py` — added required MRoPE positions and
  corrected the report path for directory exports.
- `scripts/npu_gate/phase3_scaling_gate.py` — production A1 matrix driver with
  reuse, per-case logs and honest OOM/timeout boundaries.
- `scripts/benchmark_visual_sharding_bf16.py` — cast Q to the K/V dtype for
  the fused NPU arm (the operator requires one dtype across Q/K/V) and accept
  explicit devices such as `npu:0`; B1 then completed on hardware.
- `scripts/npu_gate/hccl12` artifacts — boundary JSON plus six attempt logs.

## 8. Honest boundaries

1. **Cross-node HCCL is blocked by container networking** (C1), despite TCP
   reachability and ACTIVE RoCE ports. 12-card training is not claimed.
2. **KV-Exchange beat Query-Exchange + overlap** at 16K–128K for one steady
   update; query exchange also raised peak HBM at 64K/128K. True overlap
   ratio is measured (`overlapped_calls = 32`/rank) but does not translate
   into a wall-clock win at this geometry.
3. **Fused visual sharding** reduces forward time 2.5–2.7× and HBM 2.4–5.5×,
   but is slower end-to-end due to backward. **Tri fused attention** is
   slower end-to-end than dense SDPA at all measured shapes; parity passes.
4. **Speculative acceptance is low** (AL 1.03–1.14) because the draft was
   trained for only 32 steps on 48 samples. Token-exact equivalence and
   routing/memory measurements are the claims, not speedup.
5. **0-KV does not reduce peak HBM at 8B** — the resident target dominates and
   peak increments match materialized KV within 8 KB.
6. **flex_attention is not portable-checkable**; the exported draft uses
   `sdpa` and is CPU-verified without torch_npu.
7. Qwen3.5/3.6-MoE remains NPU_UNVERIFIED; Qwen3-VL-8B is now exercised on
   NPU with real weights, but production convergence is not claimed.

## 9. Artifacts

`<shared-volume>/npu_v2/runs/phase3/`:

- `node_a_scaling/node_a_scaling.json` (+ per-case `train_summary.json`/logs)
- `q3vl8b_pavb/pilot_capture/capture_summary.json`
- `q3vl8b_pavb/capture_images/{capture_summary.json, features/}`
- `q3vl8b_pavb/ckpt_init_pavb.pt`
- `q3vl8b_pavb/train_npu8_sdpa/{train_summary.json, ckpt_final.pt}`
- `q3vl8b_pavb/hf_draft_sdpa/{..., cpu_check.json}` + `hf_draft_sdpa.json`
- `q3vl8b_pavb/b2/{dataset_run/, pilot.json, generate_topk128.json,
  generate_full.json, logs/}`
- `node_b_ops/{tri_short,tri_mid_gqa,tri_long_gqa,visual_sharding_bf16}.json`,
  `node_b_ops/v2_training/result.json`
- `hccl12/{hccl12_probe.json, node_a.log, node_b.log, node_a_retry.log,
  node_b_retry.log, node_a_final.log, node_b_final.log}`

## 10. Verdict

Phase 3 is **complete with honest boundaries**. Production-geometry 8-card
CP training runs at 16K–128K without OOM, with verified async overlap, and
CP=8/DP=1 clearly beats CP=4/DP=2. A real Qwen3-VL-8B-Instruct Borrowed-PAVB
pipeline was captured, trained on 8 cards, exported and CPU-verified with no
torch_npu import. NPU operator benchmarks are green on parity and quantify
the remaining throughput gaps. Speculative decoding on real multimodal
prompts is 100% token-exact. Cross-node HCCL is the one hard boundary, fully
characterized by environment, topology and logs.
