# NPU status

Updated: 2026-12-08. Hardware: two containers, 8× and 4× Ascend 910B3 (CANN 9.0.0, PyTorch 2.10.0, TorchNPU 2.10.0).

| Scope | Evidence |
|---|---|
| Runtime, RNG, memory, SDPA/GQA/BF16 and draft gradients | NPU_SMOKE_PASSED |
| Seven methods: synthetic updates, deterministic resume, export/reload | NPU_SMOKE_PASSED |
| Qwen2.5-VL-3B: seven methods, 10 BF16 offline steps each | NPU_SMOKE_PASSED |
| Seven methods: four-prompt sequential token-exact eval, init and trained checkpoints | NPU_SMOKE_PASSED |
| DFlash: 200 synthetic steps with exact midpoint resume and memory samples | NPU_SMOKE_PASSED |
| DFlash: 200 real-target feature steps | NPU_SMOKE_PASSED |
| DFlash: online, cross-device teacher/drafter, sharded target | NPU_SMOKE_PASSED |
| Fused `npu_fusion_attention` + `npu_fusion_attention_grad` (`BNSD` & 3-launch `TND`, `grad_fallback_calls=0`) | NPU_VERIFIED (Sprint 1) |
| HCCL CP/DP visual-sharded training equivalence, 4 and 8 cards | NPU_VERIFIED (Phase 2c & Sprint 1) |
| AGENTS.md Table 3: 8-card 32K–256K scaling (V2 vs KV-Exchange vs 1× SDPA/chunked) + 32K real `Qwen3-VL-8B` native-borrowed loop | NPU_VERIFIED (Sprint 2b) |
| AGENTS.md Table 2 & 4: `Qwen3-VL-8B` matched P0 pair (2,048 refs, 256 updates, 480 held-out images, 4,000-rep bootstrap CI) | NPU_VERIFIED (Sprint 2b) |
| AGENTS.md Table 1: Exclusive `npu:0` AR vs Projected vs Borrowed 0-KV (64 img × 64 tok × 3 repeats, 100% token-exact) | NPU_VERIFIED (Sprint 2b) |
| AGENTS.md Table 1 Supplement: Zero-retrain GPU-200K `DFlash` & `DSpark` on `npu:0` (`2.157×` / `2.289×` vs AR, `31.0 / 33.1 tok/s`) | NPU_VERIFIED (Sprint 2b) |
| Warm-start Borrowed 0-KV + PAVB (`run768`): `64/64` sequential exact (`AL=2.340`, `0 B` KV), `1.53×` parallel speedup vs AR | NPU_VERIFIED (Sprint 3) |
| Real natural `Video-MME` 32K–128K 8-card training (128K native-borrowed fastest `0.725 s` vs KV `0.846 s`) & 8K–32K 0-KV inference | NPU_VERIFIED (Sprint 3) |
| `Qwen3.6-35B-A3B` MoE full BF16 on 2× 910B3 (`37.2–38.1 / 35.0 GB`): `400K DFlash` `AL=3.510`, `400K DSpark` `AL=4.188` | NPU_VERIFIED (Sprint 3) |
| `torch.npu.NPUGraph` (ACLGraph) probe on `npu:0`: `2.07×` bitwise-exact DSpark drafter (`8.93→4.31 ms`), `3.34×` 8B decode (`83.2→24.9 ms`) | NPU_VERIFIED (Sprint 3) |
| 12-card cross-node HCCL | BLOCKED by container networking (measured boundary, Phase 3 C1 & Sprint 2b) |

Exact model/method/mode scopes, commands and measurements are in
[HARDWARE_RESULTS.md](HARDWARE_RESULTS.md). Machine-readable evidence:
[phase3_2026-12-07_results.json](phase3_2026-12-07_results.json),
[agents_table3_npu.json](agents_table3_npu.json),
[agents_tables124_npu.json](agents_tables124_npu.json),
[sprint3_node_a_video_pavb.json](sprint3_node_a_video_pavb.json),
[sprint3_node_b_qwen36_aclgraph.json](sprint3_node_b_qwen36_aclgraph.json), and reports
[Sprint 1](../../reports/SPRINT1_NPU_PERF_REPORT.md),
[AGENTS Table 3](../../reports/AGENTS_NPU_TABLE3_REPORT.md),
[AGENTS Tables 1/2/4](../../reports/AGENTS_NPU_TABLES124_REPORT.md),
[Sprint 3 Video & PAVB](../../reports/SPRINT3_NPU_VIDEO_AND_PAVB_REPORT.md), and
[Sprint 3 Qwen3.6 & ACLGraph](../../reports/SPRINT3_NPU_QWEN36_AND_ACLGRAPH_REPORT.md).

Remaining boundaries:

- Cross-node HCCL is blocked: containers expose only `eth0` `/32` over an
  overlay; TCP rendezvous works, but the HCCL cross-server communicator never
  establishes (`EI0001`). Intra-node 4/8-card HCCL is verified (`52.81 / 113.19 GB/s`).
- After Sprint 1 (`npu_fusion_attention_grad` + `NPU_VISUAL_CHUNK_ROWS=16384`),
  8-card `VelaDraft V2` beats `KV-Exchange` at 128K (`0.3625` vs `0.3932 s`, 8.5% faster)
  and 256K (`0.5331` vs `0.6444 s`, 20.9% faster, `26.25` vs `27.96 GiB`), while
  single-card dense SDPA and 16K-chunked SDPA both OOM at 256K. Visual sharding
  BF16 fused fwd+bwd is `1.38–2.62×` faster than chunked PyTorch; 3-launch TND
  tri-attention is `3.26–4.77×` faster than Phase 3 (`33.3–51.7 ms`) but remains
  `6.3–15.0×` slower than dense SDPA at small shapes.
- In AGENTS Table 2 (256 updates on 2,048 rows), `borrowed_topk` exceeds
  `projected_topk` by `+0.0685` Macro AL (`1.1980` vs `1.1295`, 95% CI
  `[0.0643, 0.0727]`, 960/960 token-exact); in Table 1 (`npu:0` eager TorchNPU),
  native AR reaches `14.96/14.19 tok/s` vs 256-update Projected `12.48` and Borrowed
  `11.36` (under sequential verify at AL `1.13–1.20`), whereas zero-retrain GPU-200K
  checkpoints achieve **`2.157×`** (`200K DFlash`, `AL=3.2757`, `31.00 tok/s`) and
  **`2.289×`** (`200K DSpark`, `AL=3.6013`, `33.12 tok/s`) under `parallel` verify,
  and **100% token-exact** (`192/192`, `AL=3.2903`) under `sequential` verify.
- SGLang and vLLM-Ascend production serving engines remain `BLOCKED` on this stack.
- In Sprint 3 on `Qwen3.6-35B-A3B` (2× 910B3 full BF16, zero quantization), zero-retrain
  `400K DFlash` reaches `AL=3.510` and `400K DSpark` reaches `AL=4.188` under sequential
  verify, while parallel verify drops quality (`3.510→2.294`) because
  `Qwen35MoeAdapter.cache_crop_rollback=False` (GatedDeltaNet recurrent states cannot be
  cropped by `past_key_values.crop()`), and NPU lacks a fused GDN chunk kernel so eager
  verify stays slower than AR (`0.36–0.52×`).
- In Sprint 3 on real natural `Video-MME` clips, 8-card 128K native-borrowed training is
  fastest (`0.725 s` vs `0.846 s` KV-exchange, saving ~5.6 GiB reserved HBM), and
  single-card `npu:0` 0-KV PAVB beats AR on 8K–32K (`1.075–1.375×`), while 64K single-card
  speculative OOMs at `54.8–59.4 GiB` where AR completes.
- `torch.npu.NPUGraph` captures all three tested regions on CANN 9.0.0 (`2.07×` bitwise-exact
  DSpark drafter, `3.34×` static-cache 8B decode), but 8B decode logits show `3.07` bf16 max
  abs diff vs eager and require token-level argmax verification before production rollout.
- `flex_attention` is not routed on NPU and exported drafts use `sdpa` for
  portable CPU loading without `torch_npu`.
- No CUDA hardware regression ran in this session; no matched GPU/NPU
  speedup comparison is claimed.
- Bitwise resume was checked with deterministic operators in the acceptance
  harness. Default CLI BF16 training is not claimed bitwise deterministic.
