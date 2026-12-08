# AGENTS Table 3 — Ascend 910B3 Node A Report (Sprint 2b)

All Table 3 Panel A/B rows below were measured on a single isolated node,
`ascend910b3-node-a` (8× Ascend 910B3, 60.96 GiB HBM per card, 192 CPUs, full
intra-node HCCS mesh). Node B was not touched in this round; the only
cross-node statement is the carried Phase 3 boundary marked BLOCKED below.
Every case ran the same repository driver (`scripts/train_visual_sharded.py`)
with the same 5-layer hidden=4096 BF16 production geometry, the same synthetic
input order, and the same device-synchronized per-update timing boundary.

## Environment and preflight

| Item | Value |
|---|---|
| CANN | 9.0.0 (`/opt/veladraft-ascend/cann`, via `npu_v2/env.sh`) |
| torch / torch-npu | 2.10.0+cpu / 2.10.0 |
| transformers / Python | 5.12.1 / 3.10.12 (`/opt/veladraft-env`) |
| doctor | `ok`, backend status `NPU_UNVERIFIED`, 8 devices visible |
| topology | 8-rank HCCS full mesh (`topo.txt`) |
| target | Qwen3-VL-8B-Instruct, bf16, `npu:0` |

Protocol for Panel A Rows 1–4: one synthetic reference per case, 6 updates
with 2 warmup, two independent process repeats; each cell therefore aggregates
8 measured updates, reported as the median steady-state `train_step_seconds`
and the maximum allocator peak across measured updates. Row 5 uses the real
captured reference described in its own section.

Geometry: 32 Q / 8 KV heads, head_dim 128, block 16, 64 anchors requested,
vocab 151936, mask token 151669, target layers [1, 17, 33], bf16 draft with
FP32 master weights and optimizer state.

## Panel A — attention and topology arms

Cells are **median steady-state seconds per update / peak allocator GiB per
rank**. OOM entries show the actual allocator failure.

| Row | Arm (world, CP) | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| 1 | `sdpa-dense` (1,1) | 0.3787 / 23.96 | 0.5905 / 26.57 | 1.0065 / 35.87 | **OOM** |
| 2 | `sdpa-chunked` 256-row (1,1) | 3.9015 / 54.95 | **OOM** | **OOM** | **OOM** |
| 2b | `sdpa-chunked` 16K-row (1,1, diagnostic) | 1.9492 / 34.04 | 3.6506 / 38.75 | 7.1322 / 48.18 | **OOM** |
| 3 | CP8 KV-exchange (8,8) | 0.2339 / 23.30 | 0.2858 / 23.39 | 0.3932 / 23.58 | 0.6444 / 27.96 |
| 4 | CP8 VelaDraft V2 (8,8) | 0.2578 / 23.42 | 0.2867 / 23.59 | 0.3625 / 24.40 | 0.5331 / 26.25 |

Repeatability was tight: per-length repeat medians differ by ≤ 1.1% in every
Panel A cell.

Observed boundaries (verbatim allocator lines, host fields stripped):

- Row 1 at 256K: `NPU out of memory. Tried to allocate 4.02 GiB (60.96 GiB total; 41.53 GiB already allocated; 3.56 GiB free; 56.83 GiB reserved)` — both repeats.
- Row 2 at 64K: `Tried to allocate 34.00 MiB (57.85 GiB already allocated; 5.48 MiB free; 60.53 GiB reserved)`; 128K and 256K also OOM.
- Row 2b at 256K: `Tried to allocate 2.00 GiB (55.42 GiB already allocated; 1.73 GiB free; 58.78 GiB reserved)`.

Row 2 is the exact Python `sdpa_chunked` path (`--visual-exchange query`, no
fusion). `flex_attention` is still not routed on NPU (COMPATIBILITY.md), so the
PyTorch chunked path is the honest single-card chunked baseline. At 32K the
dense path is 10.3× faster at 2.29× lower peak; at 64K the 256-row chunked path
no longer fits, while the 16K-row chunk reaches 128K before exhausting HBM.

Row 4 adds `--fused-visual --frozen-visual-kv --grad-bucket-mib 64
--overlap-gradients`. Its real gradient counters are identical at every length:
42 all-reduce calls per rank, 32 issued during backward (overlapped), largest
packed buffer 33,554,432 B, 2,516,716,544 B of gradient input per rank. Row 3
uses 58 individual all-reduce calls and 0 overlapped.

V2 vs KV-exchange at 8 cards: V2 is 10% slower at 32K, at parity at 64K, 8.5%
faster at 128K and 20.9% faster at 256K, with 6.5% lower peak HBM at 256K. The
longer the context, the larger the V2 win; at 32K the fused/frozen path pays a
small fixed overhead.

## Panel B — strong scaling and DP placement

VelaDraft arm: query exchange + fused visual + frozen K/V, no gradient overlap
(so CP < world stays legal). Medians of two independent runs.

| Arm | 32K s | 64K s | Peak 32K/64K GiB |
|---|---|---|---|
| CP=1 (`cp1-v2`) | 0.4692 | 0.7102 | 25.26 / 30.09 |
| CP=2 (`cp2-v2`) | 0.5104 | 0.6336 | 23.95 / 24.66 |
| CP=4 (`cp4-v2`) | 0.3274 | 0.3857 | 23.59 / 23.94 |
| CP=8, DP=1 (`cp8dp1-v2`) | 0.2586 | 0.2804 | 23.42 / 23.59 |
| CP=4, DP=2 (`cp4dp2-v2`) | 0.2769 | 0.3307 | 23.59 / 23.94 |

Strong scaling versus CP=1:

| Length | CP=2 speedup / efficiency | CP=4 | CP=8 |
|---|---|---|---|
| 32K | 0.92× / 46% | 1.43× / 36% | 1.81× / 23% |
| 64K | 1.12× / 56% | 1.84× / 46% | 2.53× / 32% |

CP=2 is actually 8% slower than CP=1 at 32K: the per-rank slice is too small to
amortize the added collective. Scaling improves monotonically with context, and
CP=8 reaches 2.53× at 64K.

CP=8/DP=1 beats CP=4/DP=2 on both lengths: 0.2586 vs 0.2769 s at 32K (1.07×)
and 0.2804 vs 0.3307 s at 64K (1.18×), at equal or slightly lower peak HBM.

## HCCS collective probe

Fresh 8/64 MiB all-reduce probe (20 iterations, 5 warmup). The shipped
`npu_v2/scripts/hccl_smoke.py` has an all-gather shape bug under torch 2.10
(output must be world×input); a corrected copy was placed in the run directory
with the bandwidth formulas unchanged.

| World | 8 MiB bus / algo GB/s | 64 MiB bus / algo GB/s |
|---|---|---|
| 2 | 16.98 / 16.98 | 18.32 / 18.32 |
| 4 | 39.23 / 26.16 | 52.81 / 35.20 |
| 8 | 54.23 / 30.99 | 113.19 / 64.68 |

All gather/scatter/all-reduce correctness checks pass. The fresh probe
reproduces the Phase 2c reference points — 52.8 GB/s at 4 ranks and 113.1 GB/s
at 8 ranks (64 MiB bus), matching the archived Node A record (113.08 GB/s).

## Panel A Row 5 — real Qwen3-VL 32K capture and native-borrowed training

Input: 224 distinct real held-out panel images (TextVQA/ChartQA/DocVQA),
resized to 448×672 and ordered by file name, forming a 224-frame, 8 fps
sequence. The isolated environment has no natural video asset, so this is an
**assembled image sequence**, explicitly labelled as such in
`media_metadata.json`; it is not a captured natural video. The real Qwen3-VL-8B
vision encoder produces 32,928 video tokens (`grid_thw = [112, 28, 42]`),
33,961 sequence tokens including the 48-token teacher answer.

Two stores were captured on `npu:0` from the identical frames/question/contract
(same `prompt_ids_sha256` and answer IDs):

| Capture | Store | Shards | Tokens | Capture phase | Peak | Size |
|---|---|---|---|---|---|---|
| native borrowed (layers 17/25/33) | `real_32k_store` | 8 | 32,928 video / 33,961 seq | read 0.71 s, load 22.99 s, encode 1.34 s, generate 12.32 s, capture 8.48 s | 26.67 GiB | 2.8 GiB |
| projected control | `real_32k_store_projected` | — | 32,928 video / 33,961 seq | read 0.32 s, load 20.91 s, encode 1.85 s, capture 10.10 s | 23.99 GiB | 797 MiB |

The projected capture reused the native store's teacher answer and target head
(`--reference`, `--target-head`), so its timing is feature-only and has no
`generate_reference` phase.

Training: 8 ranks, CP=8, DP=1, bf16, seed 419, 8 updates, 4,116 visual rows per
rank, `--grad-bucket-mib 64 --overlap-gradients`. 64 anchors were requested; the
48-token teacher answer provides only 41 eligible block-8 anchors, so the
candidate pool saturates at 41 (reported per rank as [5,5,5,5,5,5,5,6]); no
synthetic padding was used.

| Arm | Losses (8 updates) | Finite | Steady train s | Steady end-to-end s | Peak | Grad calls / overlapped / pack |
|---|---|---|---|---|---|---|
| native-borrowed `query+fused+frozen+native+prefetch` | 12.05 → 4.39 | yes | 0.1937 | 0.1938 | 15.42 GiB | 26 / 16 / 32 MiB |
| KV-exchange `kv` on projected store | 13.82 → 5.09 | yes | 0.1610 | 0.2040 | 15.39 GiB | 26 / 16 / 32 MiB |

Both arms update the draft, produce no NaN/Inf, and carry identical optimizer,
mesh, seed, gradient counters and anchor geometry. Visible input cost per
update is 0.0001 s for native borrowed (prefetch hides the host read) versus
0.043 s for KV exchange; end-to-end at steady state the native arm is 1.05×
faster, while the KV arm's isolated `train_step_seconds` is lower.

## Boundaries and limitations

- Single-card dense 256K and single-card chunked 64K+ are hard OOM boundaries
  with the allocator lines above; they are reported, not bypassed.
- 8-card rows pass at all four lengths, including 256K.
- `flex_attention` is not routed on NPU; Row 2 is the `sdpa_chunked` path.
- The 12-rank cross-node case remains **BLOCKED**: rendezvous succeeds but HCCL
  collective setup fails with EI0001/hang, and the container network is
  eth0/32 with no cross-pod RoCE/HCCS. This is a carried Phase 3 boundary
  (Node B out of scope for this round); leftover processes were 0.
- Rows 1–4 use synthetic production geometry because no offline feature stores
  exist at 32K–256K on the isolated node; Row 5 uses the real target capture.
- Timings are throughput measurements on this node and are not a determinism
  claim; HCCL is not bitwise reproducible (Phase 2c envelope retained).

## Reproduction

All artifacts (driver, per-case directories and logs, `results.jsonl`, capture
stores, HCCL probes) are under `agents_eval/runs/node_a_table3/`:

```bash
# Panel A Rows 1-2 + 2b
python table3_driver.py --root <run> --group panelA --arms sdpa-chunked sdpa-chunked-16k --steps 6 --warmup 2 --repeats 2
# Panel A Rows 3-4
python table3_driver.py --root <run> --group panelA --arms cp8-kv cp8-v2 --steps 6 --warmup 2 --repeats 2
# Panel B
python table3_driver.py --root <run> --group all --arms cp1-v2 cp2-v2 cp4-v2 cp8dp1-v2 cp4dp2-v2 --steps 6 --warmup 2 --repeats 2
# Row 5 capture (native, then projected with --reference/--target-head)
python scripts/capture_video_features.py --config agents_eval/configs/qwen3_vl_8b_npu.yaml \
  --contract agents_eval/video/contract.json --frames agents_eval/video/frames_224x448x672.npy \
  --media-metadata agents_eval/video/media_metadata.json --question "Describe the images in this sequence." \
  --borrowed-visual-layers 17 25 33 --borrowed-visual-shards 8 --device npu:0 --out <run>/real_32k_store
# Row 5 training (native arm shown; KV control swaps the store and flags)
torchrun --standalone --nproc-per-node=8 scripts/train_visual_sharded.py --backend hccl \
  --context-parallel-size 8 --visual-exchange query --fused-visual --frozen-visual-kv \
  --native-borrowed-kv --prefetch-native-kv --grad-bucket-mib 64 --overlap-gradients \
  --features <run>/real_32k_store/features --contract agents_eval/video/contract.json \
  --checkpoint ckpt_init.pt --steps 8 --anchors 64 --seed 419 --profile-phases \
  --no-save-weights --out <run>/real32k_train_native
# HCCS (corrected probe)
torchrun --standalone --nproc-per-node=8 hccl/hccl_smoke_fixed.py
```

## Verdict

Panel A and Panel B are complete on Node A with real measurements and honest
OOM boundaries: dense SDPA dominates single-card short context, CP8 KV-exchange
is the fastest 8-card baseline at 32K–128K, and VelaDraft V2 overtakes it at
128K/256K while using less HBM at 256K. Panel B shows sublinear short-context
scaling, strengthening with context length, and favors CP=8/DP=1 over
CP=4/DP=2. The real 32,928-token Qwen3-VL capture trains cleanly for 8 updates
in both native-borrowed and KV-exchange forms; native prefetch wins end-to-end
by about 5% at steady state. The only missing Table 3 item is the cross-node
12-card case, which remains BLOCKED by the absence of cross-pod RoCE/HCCS.
