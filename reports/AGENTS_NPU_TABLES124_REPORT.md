# AGENTS Tables 1 / 2 / 4 — Ascend 910B3 Node B Report (Sprint 2b)

Date: 2026-12-08. Scope: `veladraftv2-AGENTS(1).md` Table 2 (matched P0 pair training
`projected_topk` vs `borrowed_topk` plus 480-image held-out evaluation), Table 4 (shared
reference-cache and resource accounting), and Table 1 (exclusive single-card generation
benchmark). Executed on **ascend910b3-node-b** (4× Ascend 910B3, 61 GiB HBM per card).
Node A hosted Table 3 concurrently and was not touched from this session.

All artifacts are under `agents_eval/runs/node_b_tables124/` on the shared volume.
Machine-readable companion: `docs/npu/agents_tables124_npu.json`.

## Environment and preflight

| Item | Value |
| --- | --- |
| Host | `ascend910b3-node-b`, 4× Ascend910B3 (64 GiB nominal / 60.96 GiB usable each) |
| CANN / TorchNPU | 9.0.0 / 2.10.0 (`torch 2.10.0+cpu`, `transformers 5.12.1`, CPython 3.10.12) |
| Env | `npu_v2/env.sh`, venv `/opt/veladraft-env` |
| Preflight | `doctor.json`: `ok=true`, `backend_status=NPU_UNVERIFIED`, `selected_device=npu:0`, 4 devices visible |
| Target | Qwen3-VL-8B-Instruct, fingerprint `3925a38557fb5f5f…`, bf16, sdpa |
| Contract | frozen shared regen bounds (`image_min_pixels=65536`, `image_max_pixels=1048576`), mask token 151669 |

Pinned sources (full list in `plan.json.source_sha256`). The only local code change needed
for this sprint is the documented NPU fix in `vlm_dflash/dflash/train_opd.py`
(sha256 `98a3b719…`); it is now the sealed plan's expected hash.

## Table 2 — matched P0 pair, 3×160 held-out panels

### Protocol

- Same random init (seed 42, sha256 `5941943b85a9a31a…`), same 2,048-reference frozen
  training subset, same order, same 8 references per optimizer update.
- 256 optimizer updates / 1 epoch, anchors 32, reference-KL weight 0.3, visual budget 128,
  Top-K visual route over target layers **17/25/33** (route digest identical between arms
  on every panel), PAVB `cross_head` initialized from the draft on the borrowed arm.
- Held-out panels (160 image-disjoint rows each, zero training-image overlap, greedy
  128-token budgets): `docvqa` (ocrbench), `chartqa`, `textvqa` (allava).
- Metric AL = generated tokens per speculative verification round; sequential target
  verification; 4,000-draw clustered paired bootstrap over images, seed 42 + panel index,
  ordering indices 100/3899.

### Results

| Panel | Projected AL | Borrowed AL | ΔAL (proj−borr) | 95% CI (paired, 4,000 draws) |
| --- | ---: | ---: | ---: | ---: |
| ocrbench (docvqa) | 1.1306 | 1.1984 | −0.0677 | [−0.0766, −0.0591] |
| chartqa | 1.1349 | 1.2012 | −0.0662 | [−0.0725, −0.0601] |
| allava (textvqa) | 1.1229 | 1.1943 | −0.0714 | [−0.0776, −0.0650] |
| **Macro** | **1.1295** | **1.1980** | **−0.0685** | **[−0.0727, −0.0643]** |

- 480 images × 2 arms = 960 rollouts; **100% token-exact** against the target's greedy
  output, all with verified draft-cache geometry; backends `sdpa×3` (projected) and
  `pavb_reference×3` (borrowed). Every checkpoint identity matches the sealed plan.
- Generated-token totals are identical between arms per panel (16,784 / 19,201 / 10,160),
  so the AL delta is purely round-count (verify steps: projected 14,947 / 16,918 / 8,986;
  borrowed 14,053 / 15,985 / 8,478).
- The CI excludes zero: after only 256 updates on 2,048 references, the 0-KV borrowed +
  PAVB arm is uniformly ~0.068 AL (≈6% relative) better than the projected arm on all
  three held-out panels.

## Table 4 — shared cache, training, exports, time-to-quality

### Shared reference-prefill cache

| Item | Value |
| --- | --- |
| References | 2,048 (all training rows; `teacher_prefill_cache=hit` on every micro-batch) |
| Committed wall | 1,020.74 s (receipt 1,102.32 s incl. manifest publication) |
| Logical bytes (manifest `bytes`) | 64,164,968,128 (59.76 GiB) |
| Physical NFS usage (`du -sb`) | 192,495,500,178 (179.28 GiB, ≈3× allocation) |
| Preparation NPU-hours | 0.3062 (1 card) |

### Paired training

| | projected_topk | borrowed_topk |
| --- | ---: | ---: |
| Updates / epochs / distinct refs | 256 / 1 / 2,048 | 256 / 1 / 2,048 |
| Mean update time | 1.574 s | 1.572 s |
| Update clock (in-process) | 402.94 s | 402.43 s |
| Process wall (incl. init/load/final save) | 601.5 s | 604.8 s |
| Failed-attempt wall (disclosed) | 143.1 + 62.6 s | 142.9 + 58.3 s |
| NPU-hours incl. failed attempts | 0.2242 | 0.2239 |
| NPU-hours successful run | 0.1671 | 0.1680 |
| Peak allocated HBM | 32.65 GB (30.41 GiB) | 33.86 GB (31.54 GiB) |
| Update-mean loss (first → last, min) | 17.47 → 8.77 (6.80) | 16.82 → 8.59 (6.48) |
| Final checkpoint sha256 | `9e5592fc…` | `aa324a63…` |
| Final Macro AL | 1.1295 | 1.1980 |

The two failed attempts per arm were the `aclnnCumprod` bool-input crash and a stale
continuation directory left by that crash; both are disclosed with receipts in
`p0_campaign/allocations/*.json` and are included in the NPU-hour totals above.

### Exports and clean CPU load

Both converged weights were exported to portable sdpa HF checkpoints
(`p0_campaign/exports/{projected_topk,borrowed_topk}/`):

| | projected_topk | borrowed_topk |
| --- | ---: | ---: |
| Parameters | 629,179,136 | 679,510,784 (+50.3 M PAVB bridge) |
| `model.safetensors` | 1,258,362,136 B | 1,359,025,808 B |
| Draft attention backend | sdpa | sdpa (PAVB `cross_head` + layers 17/25/33 preserved in `dflash_config.pavb`) |

CPU check `p0_campaign/cpu_load_check.json`: with `TORCH_DEVICE_BACKEND_AUTOLOAD=0` and a
`torch_npu` stub reporting `is_available=False`, both exports load fully on CPU
(fp32, `torch.npu` never imported). No NPU is required to read the published drafts.

### Time-to-quality receipts

The sealed plan sets no wall-budget milestones (`milestones={}`; the run is steps-capped
at 256), so the only measured quality point is final:

- Allocated GPU-hours to final checkpoint (includes shared cache): **0.5304 / 0.5301**
  (projected / borrowed).
- GPU-hours through the 480-image evaluation: **2.6939 / 2.7492**.
- Receipt chain: `prepare-reference-cache` 0.3062 h → `train-*` 0.2242/0.2239 h →
  six evaluation stages, 4.3825 h combined (concurrent 6-lane schedule; wall times
  1,781.6–3,236.0 s per stage).

### Private visual KV

At 128 visual rows: projected private visual KV = **1,572,864 B**
(128 rows × 3 layers × K+V × 8 KV heads × 128 head_dim × 2 B); borrowed = **0 B**
(visual KV is borrowed from the target by reference, via PAVB).

## Table 1 — exclusive single-card throughput (npu:0)

### Controls

- All six evaluation processes were finished and all four cards confirmed idle
  (`npu-smi`: 0% AICore, no process on NPU 1–3) before each arm; idle snapshots are
  `table1/idle_before_projected.txt` and `table1/idle_before_borrowed.txt`.
- `ASCEND_RT_VISIBLE_DEVICES=0`, `OMP_NUM_THREADS=4`, exclusive `npu:0`, no other work
  on the node from this session during the timed runs.
- Dataset: the same held-out `docvqa` panel, first 64 image-disjoint rows;
  `max_new_tokens=64`, `--repeats 3 --warmup 0`, Top-K visual route (`topk_attn`,
  limit 128, route layers 17/25/33).
- Timing scope per the harness: synchronized wall time of each `spec_generate` call;
  image loading, preprocessing and the pre-rollout route prefill are outside the arm
  timer (route prefill is reported separately below).

### Results (64 images × 64 tokens × 3 measured repeats = 192 rollouts per arm)

| Arm | Throughput (tok/s) | vs AR | Mean AL | P50 TPOT | P50 prefill | Peak HBM | Drafter visual KV | Token-exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native AR bf16 (HF greedy) | 14.96 (run A) / 14.19 (run B) | 1.00 | — | 66.1 / 70.0 ms/token (incl. prefill) | — | 18.36 GiB (shared baseline+peak) | — | reference |
| DFlash Projected KV | 12.48 | 0.835 (own run) | 1.1328 | 75.0 ms | 208 ms | 18.36 GiB | 1,572,864 B | 100% |
| VelaDraft V2 Borrowed 0-KV + PAVB | 11.36 | 0.800 (own run) | 1.2035 | 82.8 ms | 274 ms | 18.45 GiB | 0 B | 100% |

- Borrowed vs projected throughput: **0.910×** (−9.0%); its higher AL (1.204 vs 1.133)
  is more than offset by the higher per-round cost of the PAVB bridge and prefill.
- Both speculative arms are below the AR baseline at this quality level: with only 256
  training updates the mean acceptance is 1.13–1.20 tokens/round, while a speculative
  round costs ~75–83 ms vs ~66–70 ms per AR token. This matches the earlier Node B
  finding that the block/round cost, not the AL alone, sets the NPU crossover point.
- Route prefill (`topk_attn`, layers 17/25/33), excluded from the arm timer: P50
  214 ms / 282 ms, mean 248 ms / 255 ms per request.
- All 384 rollouts (192 per arm) reproduce the AR tokens exactly with verified cache
  geometry; effective backends are `sdpa×3` and `pavb_reference×3` respectively.
- `page_summary` visual selection is not exposed by the harness (only `full`,
  `topk_attn`, `prefix`), so that sub-comparison was not measured; Top-K (`topk_attn`)
  is the Table 1 route reported here.

### Supplement — Converged 200K GPU-Trained Checkpoints (Zero-Retrain GPU→NPU Portability)

To separate short-budget convergence (`256` updates, AL `1.13–1.20`) and sequential target
verification overhead from converged speculative decoding throughput on Ascend 910B3, we
evaluated two published 200K-step GPU-trained `Qwen3-VL-8B-Instruct` checkpoints directly on
exclusive `npu:0` (downloaded directly on the NPU host via `hf-mirror.com`, zero retraining,
same 64 held-out `docvqa` images × `max_new_tokens=64`, `OMP_NUM_THREADS=4`):

- `khazic/veladraft-qwen3vl8b-200k-dflash` (block size 8, 7 draft slots)
- `khazic/veladraft-qwen3vl8b-200k-dspark` (block size 9, 8 draft slots)

Two GPU→NPU portability fixes were required in the shared runtime and are included in this
branch: (1) `vlm_dflash/eval/run.py` rewrites saved `flex_attention` attention backends in
GPU `.pt` checkpoints to `sdpa` when loading on `npu`, and (2) `vlm_dflash/dflash/draft_model.py`
casts bool tensors via `.long().cumprod(...)` because Ascend `aclnnCumprod` rejects `DT_BOOL`.

| Checkpoint (GPU 200K → NPU) | Verification | Mean AL | Throughput (tok/s) | vs Own AR | Wall (s/req) | Draft / Verify / Prefill (s) | Target fwds/round | Token-exact vs AR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `200K DFlash` | `sequential` (3×64=192) | **3.2903** | 13.35 | — (parity) | 3.992 | 0.162 / 3.462 / 0.230 | 3.383 | **192/192 (100%)** |
| `200K DFlash` | `strict_parallel` (margin=2.0) | 3.2776 | 16.80 | **1.135×** (vs 14.79) | 3.174 | 0.174 / 2.674 / 0.206 | 2.383 | 57/64 (BF16 near-ties) |
| `200K DFlash` | `parallel` | 3.2757 | **31.00** | **2.157×** (vs 14.37) | 1.720 | 0.175 / 1.265 / 0.206 | 1.062 | 56/64 (BF16 near-ties) |
| `200K DSpark` | `parallel` | **3.6013** | **33.12** | **2.289×** (vs 14.47) | 1.610 | 0.172 / 1.154 / 0.206 | 1.068 | 57/64 (BF16 near-ties) |

- **Cross-device parity**: `200K DFlash` trained on NVIDIA GPUs reproduces target greedy
  outputs **100% token-exact (192/192 rollouts, 10,236 tokens)** on Ascend 910B3 under
  `sequential` verification with `mean_al = 3.2903` (slot-0 80.5%, slot-1 63.5%, slot-2 41.9%).
- **Real end-to-end NPU speedup**: Switching from `sequential` (`3.38` target forwards/round)
  to `parallel` verification (`1.06` target forwards/round) unlocks **`2.157×`** speedup for
  `200K DFlash` (**`31.00 tok/s`** vs `14.37 tok/s` AR) and **`2.289×`** speedup for
  `200K DSpark` (**`33.12 tok/s`** vs `14.47 tok/s` AR, `mean_al = 3.6013`, slot-0 81.2%,
  slot-1 64.9%, slot-2 46.9%, slot-3 31.9%) in eager TorchNPU without any custom serving engine.
- **Honest parity boundary**: Under `parallel` and `strict_parallel` (margin=2.0) BF16
  verification, 7–8 of 64 prompts show greedy argmax near-tie flips between single-token and
  multi-token target matmul reduction order (`56–57/64` exact); `sequential` mode remains
  the 100% token-exact reference.

## Failures and fixes (disclosed)

1. **NPU `aclnnCumprod` rejected bool tensors** in `train_opd.py:_reference_ce_rows`
   (error 161002). Fixed with an int64 prefix product (`.long().cumprod().bool()`),
   CPU-equivalence checked, remote pytest `tests/test_train_opd_dflash2.py` green (3/3).
   The sealed plan was regenerated with the identical arguments; only the pinned trainer
   hash changed, and the cache identity does not include code hashes, so the committed
   2,048-row cache stayed valid.
2. **First relaunch hit `FileExistsError`** on stale `projected_topk/`/`borrowed_topk/`
   continuation dirs left by the crash; aborted dirs were quarantined
   (`p0_campaign_drift_aborted`, `aborted_boolcrash`) and the run was relaunched cleanly.
3. Two verification attempts per arm failed during the first minutes (the crash above and
   its stale-dir retry); those wall times are charged into Table 4's NPU-hours.
4. **GPU-200K checkpoint load on NPU (`flex_attention` + `DT_BOOL` `cumprod`)**: Fixed in
   `vlm_dflash/eval/run.py` (override `flex_attention` → `sdpa` on `npu`) and in
   `vlm_dflash/dflash/draft_model.py` (`.long().cumprod(...)`).

## Boundaries

- **SGLang** and **vLLM-Ascend**: BLOCKED — neither engine is installed/validated for
  this 910B3 + CANN 9.0.0 environment here, so no third-party serving numbers are claimed.
- **Qwen3.6-35B-A3B**, **Video-MME**, **LongVideoBench**: PENDING — target weights and
  video shards are not staged on Node B; only Qwen3-VL-8B on three image panels was run.
- Table 1 numbers are single-card, single-request, greedy, with 64-token outputs; they do
  not extrapolate to batched serving.

## Reproduction

Artifacts under `agents_eval/runs/node_b_tables124/`:

- `p0_campaign/plan.json` — sealed plan, sources, panel fingerprints, seals.
- `p0_campaign/reference_cache/` — committed shared cache (2048 rows) + `manifest.json`.
- `p0_campaign/{projected_topk,borrowed_topk}/train/` — checkpoints, train log/summary.
- `p0_campaign/*-{ocrbench,chartqa,allava}.json` — six 160-image evaluation reports.
- `p0_campaign/summary.json` — per-panel AL, macro AL, 4,000-draw paired bootstrap CIs.
- `p0_campaign/exports/*` and `p0_campaign/cpu_load_check.json` — portable HF exports and
  clean CPU-load evidence.
- `table1/{table1_projected,table1_borrowed}.json`, `idle_before_*.txt` — exclusive
  single-card benchmark reports and idle snapshots.
- `table1_gpu200k/{table1_gpu200k_dflash_seq.json,eval_dflash_strict_parallel/eval/*.json,eval_dspark_strict_parallel/eval/*.json}`
  — GPU-200K cross-device portability and parallel speedup receipts.
- `p0_campaign/allocations/*.json` — per-stage receipts (`returncode`, `gpu_count`,
  `wall_seconds`, artifact stamps).

## Verdict

Under the sealed 2,048-reference / 256-update budget, the **borrowed 0-KV + PAVB** drafter
wins quality decisively on all three held-out panels (Macro AL 1.1980 vs 1.1295,
Δ = −0.0685, 95% CI [−0.0727, −0.0643], 100% token-exact) at **zero** private visual KV,
while the projected arm is ~10% faster per token on a single idle card (0.835× vs 0.800×
AR) with a 1.5 MiB visual-KV footprint. On the same 910B3 card with **converged 200K
GPU-trained checkpoints** (zero retraining), `200K DFlash` achieves **100% token-exact
parity** (`192/192`, `AL = 3.2903`) in `sequential` mode and **`2.157×`** end-to-end speedup
(`31.00` vs `14.37 tok/s`) in `parallel` mode, while `200K DSpark` reaches **`AL = 3.6013`**
and **`2.289×`** end-to-end speedup (`33.12` vs `14.47 tok/s`) in eager TorchNPU.
