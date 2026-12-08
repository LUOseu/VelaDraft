# Sprint 3 Node A — Native Video, Borrowed 0-KV and PAVB on 8× Ascend 910B3

Date: 2026-12-08
Branch: `feat/npu-s3-video-pavb`
Host: ascend910b3-node-a (8× Ascend 910B3)
Machine-readable artifact: `docs/npu/sprint3_node_a_video_pavb.json`

## 验收摘要

- **A1（0-KV + PAVB 热身）**：在 910B3 上完成 256 步 warm-start（run256）与 512 步续训（run768，从 200K checkpoint 起累计 768 步），导出 CPU 可严格加载的 safetensors。64 图 docvqa 顺序验证 **64/64 token_exact**，drafter 私有视觉 KV **0 字节**；并行验证 192 对中 171 对精确，实测 **1.53×**（中位 1.47×），**未达到 >2.0× 目标**；strict_parallel（margin=2.0）恢复精确性 13/16 与 57/64，仍非 100%；64 图顺序端到端 **0.845×**（未加速），如实记录。
- **A2-1（8 卡真实长视频训练）**：32K / 64K / 128K 真实 Video-MME 三档 × 三种视觉数据策略（native borrowed、projected query、projected KV exchange），共 9 个单元在 8×910B3 HCCL 上全部 rc=0、loss 全程有限；稳态步时 32K 0.26–0.35 s、64K 0.41–0.54 s、128K 0.73–0.94 s；峰值分配 16.67–20.06 GiB/卡。
- **A2-2（单卡推理）**：npu:0 独占完成 8K/16K/32K × 两套 checkpoint（PAVB run768、200K projected）的全部对照；PAVB 各臂私有视觉 KV 均为 0，相对 Native AR 加速 **1.075–1.375×**；200K projected_full 在 8K/16K 为 1.325×/1.177×，32K 因 13.42 s prefill 降至 **0.677×**，同档 borrowed 仍 1.048×；64K 单卡 speculative 出现**真实 OOM**（AR 仍可 24.4 s 完成），已记录分配边界。
- **门禁**：目标 pytest 29 passed / 4 skipped（仅 CUDA / CUDA Graph 用例），rc=0；`scripts/check_docs.py` 通过；JSON 合法；脱敏命中 0；Node A 8 卡空闲。未改动冻结文档 `docs/npu/STATUS.md` 与 `docs/npu/HARDWARE_RESULTS.md`。

## 1. Environment

| Item | Value |
| --- | --- |
| Device | 8× Ascend 910B3, 60.96 GiB usable HBM/card (65,536 MiB nominal) |
| torch / torch_npu | 2.10.0+cpu / 2.10.0 |
| transformers / CANN | 5.12.1 / 9.0.0 |
| Python / ffmpeg | 3.10.12 / 4.4.2-0ubuntu0.22.04.1 |
| Distributed | HCCL, 8 ranks, context parallel 8, data parallel 1 |
| Target | Qwen3-VL-8B-Instruct, mask token 151669, MRoPE [24,20,20] |
| Drafter | 3 layers, hidden 4096, 32 heads, 8 KV heads, head_dim 128, block 8 |

All timings are wall-clock measurements on this host. Non-NPU tests ran on the same interpreter; NPU tests ran with the project CANN environment (`<shared-volume>/npu_v2/env.sh`). The system toolkit environment alone does not initialize torch_npu on this host (CANN TBE/AOE imports a NumPy 2.0-incompatible symbol), which is an environment property, not a code failure.

## 2. A1 — Warm-started Borrowed 0-KV + PAVB

### 2.1 Contract and recipe

- Initial checkpoint: published 200K DFlash, sha256 `86b40b550dae022d8f8669302022c50aaf36441c6f36c1f0adde6628f5c6135c`.
- Target fingerprint: `3925a38557fb5f5f21e0ee2b003a9bafe0ac452d8aac2e6ee702e2288b31a1ac`.
- Draft layers [1, 17, 33]; native KV target layers [17, 25, 33]; PAVB cross_head, all parameters trainable.
- Warm-start objective: reference CE; horizon 7, anchors 32, branches 2, temperature 1.0, chunk rows 64, references/update 8, borrowed visual budget 128, top-k attention selection, packed anchors, frozen visual backward.
- run256: 256 updates from the 200K checkpoint, LR 1.2e-4 → 6e-5, npu:0.
- run768: 512 continued updates (total 768 from the 200K checkpoint), LR 6e-5 constant.
- Parameter count after PAVB: **679,510,784**; PAVB **50,331,648** (7.41%).

### 2.2 Training

| Run | Updates | Wall (s) | Mean s/update | Update loss first → last | Min / max | Grad norm first → last | Peak alloc (GiB) | Final ckpt (bytes) |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| run256 | 256 | 874.82 | 3.4172 | 4.2325 → 3.8707 | 3.2627 / 5.9653 | 5.2366 → 2.3931 | 31.55 | 1,359,039,548 |
| run768 | 512 | 1753.04 | 3.4239 | 2.6835 → 3.8106 | 1.7791 / 5.6397 | 3.1358 → 2.0326 | 31.55 | 1,359,042,236 |

All per-update losses are finite (no NaN/Inf). Update loss is the mean of the eight micro-batch losses in the JSONL log. The run768 per-update loss drifts upward on the heterogeneous mixed-domain stream, so acceptance, not loss, is the operative metric; the 16-image probe improved mean AL from 2.284 (run256) to 2.385 (run768), and run768 was selected for all A1/A2-2 evaluation.

### 2.3 Export

| Run | Safetensors bytes | SHA-256 | CPU strict load |
| --- | ---: | --- | --- |
| run256 | 1,359,025,808 | `b18cad7ec7b46b5cbc9e03b4f5d40cded34b1b5343b6f98522e9cf08cb5630f7` | verified during export |
| run768 | 1,359,025,808 | `6addab12f460b7e4d9293b3b5e31c58282060d9b2118c66e6eb3e1bc35b9d166` | verified during export |

Each export directory contains algorithm.json, checksums.json, config.json, draft_config.json, model.safetensors, model_card.md, target_contract.json, training_manifest.json.

### 2.4 64-image docvqa

Panel: 64 images; prompt tokens mean 1007.95 (435–1038); visual tokens mean 987.38 (418–1008); block size 8; max_new_tokens 64; borrowed visual limit 128.

Definitions: speedup = Native-AR wall / arm wall per sample (greedy); Mean AL = generated tokens per verification round (new_tokens / rounds); acceptance = accepted draft tokens / proposed draft tokens; TNR = target forwards per round; private visual KV counts only drafter-owned bytes.

| Arm | Verification | Samples | Speedup | Mean AL | Acceptance | Exact prompts | TNR | Private visual KV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Borrowed 0-KV | sequential | 64 | 0.845× | 2.340 | 20.35% | 64/64 | 2.398 | 0 B |
| Borrowed 0-KV, SDPA | sequential | 64 | 0.849× | 2.340 | 20.35% | 64/64 | 2.398 | 0 B |
| Borrowed 0-KV | parallel | 192 (3×64) | 1.53× (median 1.47×) | 2.341 | 20.33% | 171/192 | 1.044 | 0 B |
| Projected 200K, budget 128 | sequential | 64 | 0.883× | 2.832 | 27.89% | 64/64 | 2.903 | 1,572,864 B (128 rows) |
| Borrowed 0-KV | strict, margin 2.0 | 16 | 1.044× | 2.384 | 21.12% | 13/16 | — | 0 B |
| Borrowed 0-KV | strict, margin 2.0 | 64 | 0.971× | 2.337 | 20.31% | 57/64 | — | 0 B |

Per-slot acceptance, sequential 0-KV (slots 1–7): 62.50%, 37.55%, 20.55%, 10.60%, 4.32%, 2.04%, 0.38%. The first slot carries most of the gain; the tail collapses, which bounds Mean AL near 2.34 for this drafter.

Strict-parallel fallback behavior: 108/365 rounds (29.59%) at 16 images and 427/1465 rounds (29.15%) at 64 images; minimum decision margin 0.0 in both cases. A positive margin is therefore not a sufficient exactness guarantee.

Probe runs (16 images, sequential): run256 0.860× / AL 2.284 / 16/16 exact; run768 0.866× / AL 2.385 / 16/16 exact.

### 2.5 A1 interpretation and target status

| Target | Status | Evidence |
| --- | --- | --- |
| Drafter-memory private visual KV = 0 | **Met** | cache_geometry_verified on every borrowed arm; zero private bytes |
| Sequential 64/64 token_exact | **Met** | identical token streams on 64 images |
| Mean AL and per-slot acceptance reported | **Met** | AL 2.340, slot curve above |
| CPU-loadable HF export | **Met** | strict load during export, checksums present |
| Parallel e2e > 2.0× vs Native AR | **Not met** | 1.53× mean / 1.47× median |
| Parallel mode keeps exactness | **Not met** | 171/192 pairs |
| strict_parallel restores 100% exactness | **Not met** | 13/16 and 57/64 |
| Sequential e2e > 1.0× vs Native AR | **Not met** | 0.845× |

The 0-KV correctness contract holds exactly. On this 910B3 host the batch-1 verification cost and PAVB overhead outweigh the 2.34 tokens/round at this horizon, so sequential e2e is slower than Native AR; parallel verification recovers 1.53× but sacrifices exactness on 21 of 192 pairs. These are reported as measured, not relaxed.

## 3. A2-1 — 8-rank real Video-MME long-video training

### 3.1 Protocol

HCCL with 8 ranks; context parallel 8, data parallel 1; draft and optimizer in float32; anchors 32; supervised slots 224; visual chunk 1024 rows; CE chunk 128; gradient bucket 64 MiB with overlapped gradients; frozen visual KV; LR 2e-5; seed 419; offline captured features; initial checkpoint 200K DFlash (PAVB-free) sha256 `86b40b550dae022d8f8669302022c50aaf36441c6f36c1f0adde6628f5c6135c`; feature digest `0756f503ef7c845b2aedf7ba73f403f381acb89cdb78bdf691cfc0409093fb1d`. All-reduce calls 26/rank, overlapped 16/rank, readiness 3/rank, max pack 32 MiB.

The PAVB-free checkpoint is required for the sharded trainer: a PAVB-bearing replica would leave PAVB parameters without gradients on ranks that do not execute the borrowing path, which the gradient reducer rejects.

### 3.2 Media and captures

| Sample | Duration (s) | Source frames | Decoded frames | Decoded shape |
| --- | ---: | ---: | ---: | --- |
| Video-MME/1O1TfTrEnss | 2540.04 | 63,501 | 890 | 890×448×672×3 |
| Video-MME/068rdc75mHM | 3198.63 | 95,863 | 224 | 224×448×672×3 |

| Capture | Video tokens | Seq tokens | Spans | Capture (s) | Capture peak (GiB) | Store | Reference gen |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1O 32K projected | 32,928 | 34,211 | 112 | 8.26 | 23.99 | 3.2 G | 11.55 s / 26.74 GiB |
| 1O 32K borrowed | 32,928 | 34,211 | 112 | 9.35 | 23.99 | 2.8 G | — |
| 1O 64K projected | 65,562 | 68,025 | 223 | 22.54 | 31.57 | 3.9 G | 26.81 s / 37.03 GiB |
| 1O 64K borrowed | 65,562 | 68,025 | 223 | 23.59 | 31.57 | 3.2 G | — |
| 1O 128K projected | 130,830 | 135,635 | 445 | 69.30 | 46.71 | 5.5 G | 75.42 s / 57.58 GiB |
| 1O 128K borrowed | 130,830 | 135,635 | 445 | 69.91 | 40.55 | 4.0 G | — |
| 068 32K projected | 32,928 | 34,260 | 112 | 8.30 | 23.99 | 3.2 G | 12.16 s / 26.75 GiB |
| 068 32K borrowed | 32,928 | 34,260 | 112 | 9.29 | 23.99 | 2.8 G | — |

Borrowed captures store 8 visual shards in bfloat16 with shape [8, 128] and a 2,489,321,477-byte target head buffer; projected captures store the full visual hidden states. Borrowed capture is 0.6–1.1 s slower and 0.4–1.5 G smaller per sample because it retains the target KV side rather than the projected rows. The 128K projected capture first attempt OOM'd on npu:1 (request 3.10 GiB, 47.25 GiB allocated, 2.82 GiB free, 57.58 GiB reserved) and was rerun with `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`; the reported 46.71 GiB is the successful run.

### 3.3 Training cells

Steady s/update is the mean of all updates after the first (compile/warm-up). Hidden and native visual KV are per rank. Borrowed cells prefetch native KV; projected cells do not.

| Cell | Updates | Seq tok | Visual rows | First (s) | Steady (s) | Loss first → last | Peak alloc / reserved (GiB) | Hidden MiB/rank | Native KV MiB/rank |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 32K borrowed | 10 | 34,211 | 32,928 | 4.459 | 0.302 | 3.259 → 0.074 | 16.727 / 17.301 | 60.1 | 96.5 |
| 32K projected query | 10 | 34,211 | 32,928 | 4.326 | 0.347 | 2.773 → 0.030 | 16.668 / 17.516 | 253.1 | 0.0 |
| 32K projected KV | 10 | 34,211 | 32,928 | 4.328 | 0.257 | 2.773 → 0.030 | 16.668 / 17.186 | 253.1 | 0.0 |
| 64K borrowed | 10 | 68,025 | 65,562 | 4.910 | 0.475 | 3.333 → 0.097 | 17.026 / 17.881 | 115.5 | 192.1 |
| 64K projected query | 10 | 68,025 | 65,562 | 6.346 | 0.535 | 2.945 → 0.068 | 16.910 / 18.326 | 499.6 | 0.0 |
| 64K projected KV | 10 | 68,025 | 65,562 | 4.170 | 0.413 | 2.945 → 0.068 | 16.910 / 19.824 | 499.6 | 0.0 |
| 128K borrowed | 8 | 135,635 | 130,830 | 5.539 | 0.725 | 3.005 → 0.204 | 17.620 / 18.898 | 225.2 | 383.3 |
| 128K projected query | 8 | 135,635 | 130,830 | 8.536 | 0.936 | 2.726 → 0.129 | 17.394 / 20.031 | 991.8 | 0.0 |
| 128K projected KV | 8 | 135,635 | 130,830 | 4.345 | 0.846 | 2.726 → 0.129 | 20.060 / 24.535 | 991.8 | 0.0 |

All nine cells completed with rc=0 and all losses finite. Observations:

- KV exchange is the fastest steady path at 32K (0.257 s vs 0.302 s borrowed and 0.347 s projected query) and 64K (0.413 s vs 0.475 s and 0.535 s). At 128K native borrowed is fastest (0.725 s), ahead of KV exchange (0.846 s) and projected query (0.936 s), so the KV-exchange advantage does not extend to the longest context on this layout.
- The exchange path buys its 32K/64K speed with HBM at 128K: 20.060 GiB allocated / 24.535 GiB reserved, versus 17.620 / 18.898 for native borrowed (about 5.6 GiB more reserved for a step that is also slower than borrowed).
- Native borrowed carries target visual KV per rank (96.5 → 383.3 MiB) and prefetches it; projected carries hidden states per rank (253.1 → 991.8 MiB) and no native KV.
- Query and KV cells share identical losses at each context because supervision is identical and only visual-KV delivery differs.
- These are 8–10 update throughput/feasibility probes, not convergence runs.

## 4. A2-2 — Single-card native-video inference

### 4.1 Protocol

Device npu:0 exclusively; greedy; Native AR baseline is HF target.generate on the same prepared inputs; speculative arms use sequential target verification; max_new_tokens 16, but generation reaches EOS after **7 tokens** in every arm, so throughput is 7 / wall seconds. a1 draft uses the checkpoint default borrowed visual operator; the projected 200K draft uses SDPA because the checkpoint default FlexAttention is CUDA-only. Repeats: 2 for a1 cells, 1 for projected cells.

### 4.2 Measured cells

Cache rows are first draft cache rows (text rows only for borrowed arms). Private visual KV is drafter-owned.

| Cell | Prompt / video tok | AR (s) | AR tok/s | Cell peak (GiB) | Arm | Wall (s) | tok/s | Speedup | Cache rows | Private visual KV |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| a1 8K | 8,588 / 8,232 | 2.6882 | 2.604 | 24.365 | projected_full | 2.0137 | 3.476 | 1.335× | 364 | 0 B |
| | | | | | borrowed_stride | 1.9551 | 3.580 | 1.375× | 364 | 0 B |
| | | | | | borrowed_live | 2.0026 | 3.495 | 1.342× | 364 | 0 B |
| a1 16K | 17,116 / 16,464 | 4.5670 | 1.533 | 31.085 | projected_full | 3.9721 | 1.762 | 1.150× | 660 | 0 B |
| | | | | | borrowed_stride | 3.9234 | 1.784 | 1.164× | 660 | 0 B |
| | | | | | borrowed_live | 3.9490 | 1.773 | 1.156× | 660 | 0 B |
| a1 32K | 34,170 / 32,928 | 9.5753 | 0.731 | 44.498 | projected_full | 8.8990 | 0.787 | 1.076× | 1,250 | 0 B |
| | | | | | borrowed_stride | 8.8649 | 0.790 | 1.080× | 1,250 | 0 B |
| | | | | | borrowed_live | 8.9072 | 0.786 | 1.075× | 1,250 | 0 B |
| 200K 8K | 8,588 / 8,232 | 2.6514 | 2.640 | 24.271 | projected_full | 2.0013 | 3.498 | 1.325× | 8,596 | 96.5 MiB |
| | | | | | borrowed_stride | 2.0304 | 3.448 | 1.306× | 364 | 0 B |
| | | | | | borrowed_live | 2.2279 | 3.142 | 1.190× | 364 | 0 B |
| 200K 16K | 17,116 / 16,464 | 4.6503 | 1.505 | 30.991 | projected_full | 3.9495 | 1.772 | 1.177× | 17,124 | 192.9 MiB |
| | | | | | borrowed_stride | 3.9920 | 1.754 | 1.165× | 660 | 0 B |
| | | | | | borrowed_live | 3.9601 | 1.768 | 1.174× | 660 | 0 B |
| 200K 32K | 34,170 / 32,928 | 9.4799 | 0.738 | 44.404 | projected_full | 14.0082 | 0.500 | 0.677× | 34,178 | 385.9 MiB |
| | | | | | borrowed_stride | 9.0427 | 0.774 | 1.048× | 1,250 | 0 B |
| | | | | | borrowed_live | 9.0441 | 0.774 | 1.048× | 1,250 | 0 B |

The 200K 32K projected_full arm spent 13.421 s in target prefill (borrowed arms 8.435–8.454 s), which is why it falls below AR despite full visual caching.

### 4.3 64K capacity boundary

| Attempt | Checkpoint / allocator | AR wall (s) | Allocated (GiB) | Free (GiB) | Reserved (GiB) | Requested (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | a1 / default | 24.45 | 54.78 | 0.90 | 59.54 | 1.56 |
| 2 | a1 / expandable_segments | 24.49 | 59.43 | 0.795 | 59.66 | 1.56 |
| 3 | 200K / default | 24.39 | 59.34 | 0.914 | 59.54 | 1.56 |

Native AR always completes (about 24.4 s for 7 tokens at 67,977 prompt tokens / 65,562 video tokens). The first speculative arm then requests 1,675,037,245 bytes of verification buffers and fails under both allocators and both checkpoints. A contended attempt (17.02 GiB allocated, 59 MiB free, 98 MiB request) was excluded because a duplicate external run shared npu:0; it is not a capacity measurement. At 64K the hypothetical drafter-private projected visual KV would be 805,625,856 bytes (768.3 MiB), and the target's own visual KV is 9.00 GiB.

### 4.4 KV accounting

- Drafter private visual KV: 12,288 B/token = 3 layers × 2 × 8 heads × 128 dim × 2 B.
- Target visual KV: 147,456 B/token = 36 layers × 2 × 8 × 128 × 2 B.
- PAVB borrowed arms: 0 private visual bytes at every context; draft cache holds text rows only.

| Context | Video tokens | Target visual KV | 200K projected drafter KV |
| --- | ---: | ---: | ---: |
| 8K | 8,232 | 1.13 GiB | 96.5 MiB |
| 16K | 16,464 | 2.26 GiB | 192.9 MiB |
| 32K | 32,928 | 4.52 GiB | 385.9 MiB |
| 64K | 65,562 | 9.00 GiB | 768.3 MiB (hypothetical; OOM) |

The target's visual KV is target-owned and is not counted as drafter-private memory.

### 4.5 A2-2 interpretation

- A PAVB checkpoint auto-borrows target K/V in every arm, including the one named projected_full; its cache rows equal the text rows (364/660/1,250) and its private visual KV is 0. The projected comparison therefore requires the 200K checkpoint.
- Against Native AR, PAVB gives 1.075–1.375× at 8K–32K; the gain shrinks with context as target prefill and verification dominate, and per-video acceptance is lower than on docvqa.
- The 200K projected checkpoint is faster than AR at 8K/16K but loses at 32K because target prefill alone takes 13.42 s; borrowed arms remain 1.048×.
- 64K speculative inference is not feasible on one 61 GiB card; AR-only remains feasible. This is a measured capacity boundary.

## 5. Gates and discipline

| Gate | Result |
| --- | --- |
| Targeted pytest | 29 passed, 4 skipped (2 require CUDA, 2 require CUDA Graph), rc=0 |
| Docs check | 392 relative links, 451 referenced paths, 166 CLI flags, docs OK |
| JSON validity | `python3 -m json.tool` OK |
| Desensitization | 0 hits for account prefix, node hostnames, IP, SSH ports in all new/modified files |
| Node A idle | 8/8 cards idle, no running processes, no lingering background monitors |
| Frozen docs | `docs/npu/STATUS.md` and `docs/npu/HARDWARE_RESULTS.md` untouched |

Test command (remote, project env):

```
source <shared-volume>/npu_v2/env.sh
python -m pytest -q tests/test_benchmark_shared_visual_generate.py \
  tests/test_benchmark_shared_visual_video.py tests/test_sample_video_frames.py \
  tests/test_warmstart_borrowed_pavb.py tests/test_post_attention_value_bridge.py \
  tests/test_native_video_acceptance.py
```

## 6. Code and tests delivered

| File | Change |
| --- | --- |
| `scripts/benchmark_shared_visual_generate.py` | sequential/parallel/strict_parallel verification modes, strict margin and fallback accounting, PAVB text-only cache geometry |
| `scripts/benchmark_shared_visual_video.py` | draft attention backend override so the projected checkpoint runs SDPA on NPU |
| `scripts/sample_video_frames.py` | ffmpeg major-version-aware fps passthrough flag, loud failure on unknown banners |
| `scripts/warmstart_borrowed_pavb.py` | strict preflight of checkpoint structure, routing, target identity and continuation recipe |
| `tests/test_benchmark_shared_visual_generate.py` | parallel and strict_parallel rollout coverage |
| `tests/test_benchmark_shared_visual_video.py` | backend forwarding and default-backend coverage |
| `tests/test_sample_video_frames.py` | ffmpeg 4/5/7 flag selection and unknown-banner failure |
| `tests/test_warmstart_borrowed_pavb.py` | preflight identity mismatch and already-PAVB rejection |
| `tests/test_post_attention_value_bridge.py` | asserts automatic borrowing keeps the text-only cache |
| `docs/npu/sprint3_node_a_video_pavb.json` | machine-readable measurements |
| `reports/SPRINT3_NPU_VIDEO_AND_PAVB_REPORT.md` | this report |

## 7. Honest limitations

- A1 parallel speedup is 1.53×, not >2.0×; strict_parallel does not restore 100% exactness; sequential e2e is 0.845×.
- run768 loss drifts upward on the mixed-domain stream; acceptance gains over run256 are small (AL 2.284 → 2.385 on the probe).
- A2 uses one 42-minute video for 32K/64K/128K and a second video only at 32K; inference uses the first video only, with one repeat for projected cells.
- A2-1 cells are 8–10 updates, intended as throughput and feasibility probes.
- 64K speculative inference OOMs on a single card; only AR completes.
- FlexAttention remains unavailable on NPU; SDPA is used for the projected checkpoint, and the a1 checkpoint uses the borrowed visual operator.
- The 128K projected capture required expandable segments after a first-attempt OOM; the contended 64K attempt was excluded as invalid.
