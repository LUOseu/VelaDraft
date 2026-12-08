# Compatibility And Boundaries

Updated: 2026-12-07. The tested stack and executed scopes are recorded in
[INSTALL.md](INSTALL.md) and [HARDWARE_RESULTS.md](HARDWARE_RESULTS.md). Compact
Phase 3 metrics: [phase3_2026-12-07_results.json](phase3_2026-12-07_results.json).

## Candidate Software Stacks

TorchNPU product releases and pip package versions are different namespaces.
Use the pip version, not the product marketing version, in `pip install`.

| Upstream product | PyTorch | `torch_npu` pip package | CANN | Python | State |
|---|---|---|---|---|---|
| TorchNPU 26.0.0 | 2.10.0 | `2.10.0` | 9.0.0 toolkit + 910b ops | 3.10.14 | Tested on 2-, 4- and 8-card 910B3, aarch64, driver 26.0.rc1 |
| TorchNPU 2.12.0 | 2.12.0 | matching 2.12.0 wheel | 9.1.0 | 3.10-3.14 | Candidate, recommended by upstream |
| TorchNPU 26.1.1 | 2.10.0 | `2.10.0.post6` | 9.1.X | check the wheel metadata | Candidate, closest to the repository's tested torch 2.10.0 |
| TorchNPU 26.1.0 | 2.10.0 | `2.10.0.post4` | 9.1.0 | check the wheel metadata | Candidate |

Sources:

- https://github.com/Ascend/pytorch
- https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md
- https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_fusion_attention.md

Other rows remain candidates. The tested devices advertise 64 GiB each in
`npu-smi`; PyTorch reports 65,452,113,920 allocatable bytes per device.
Intra-node HCCS was measured at 113.08 GB/s bus for an 8-rank 64 MiB
all-reduce (Phase 2c). Cross-node HCCL is **not** available in this
environment: both containers expose only `eth0` `/32` over an overlay, TCP
rendezvous succeeds, but the HCCL cross-server communicator never completes
(Phase 3 C1 boundary).

## Runtime Rules

- `vlm_dflash.runtime` is the only device-resolution layer. Importing
  `vlm_dflash` does not import `torch_npu`.
- Explicit `cuda`/`npu` requests are checked before training writes artifacts.
  A missing backend raises `DeviceResolutionError`; there is no silent
  substitution.
- No global `transfer_to_npu` and no `torch.cuda = torch.npu` monkey patch.
- Timing uses accelerator events when available, otherwise synchronized wall
  clock. Peak/current memory returns null when the API is unavailable, never 0.
- Python, NumPy, torch and accelerator RNG states are saved in checkpoints.
  Old checkpoints without NPU RNG keys remain loadable.
- `pin_memory` stays CUDA-only. `non_blocking` is opt-in on CUDA/NPU.
  `optimizer_fused` stays CUDA-only; CPU/NPU use eager AdamW with FP32 masters.
  `torch.compile` is disabled on NPU; the eager objective path is retained.

## Attention

| Backend | Implementation | Evidence | Notes |
|---|---|---|---|
| `sdpa` | Complete | NPU_SMOKE_PASSED; Qwen3-VL-8B training/export | Full additive mask; reference semantics; portable export backend, CPU-loadable without torch_npu. |
| `sdpa_chunked` | Complete | NPU_SMOKE_PASSED; Qwen3-VL-8B 8-card training | Query-chunked mask construction, full K/V softmax per query, activation checkpointing under grad. |
| `flex_attention` | Complete | Existing CUDA evidence | Not routed on NPU. A flex export cannot pass the local CPU Inductor check (`BlockMask`); use `sdpa` for portable verification. |
| `npu_fusion` | Complete, opt-in | NPU_SMOKE_PASSED; 910B3 tri/visual probes | `torch_npu.npu_fusion_attention`, `True = masked`. Tri parity passes at atol=rtol 0.04 but is 19–70× slower than dense SDPA at 256–8192 context; fused visual sharding is 2.5–2.7× faster in forward and 2.4–5.5× lower peak HBM but slower end-to-end due to backward. Never auto-selected. |

The chunked path keeps DFlash context-prefix visibility, document isolation,
padding-block safety, bidirectional DFlash blocks and JetSpec causal blocks.
Its mask is built per query chunk; it never materializes the dense mask first.
The attention memory plan reports dense versus chunked bytes and can reject a
configuration before allocation.

## Target Models

| Family | NPU routing | State |
|---|---|---|
| Qwen2.5-VL | Same adapter, device-neutral capture/online path | 3B: seven offline methods; DFlash online and two-device placement |
| Qwen3-VL | Same adapter, untied head supported | 8B: real Borrowed PAVB capture (48 samples), 8-card HCCL training, export and CPU check; 2B DFlash short run |
| SmolVLM2 | 1-D positions and tile image path; NPU FP32 bucketize with BF16 rounding retained | See hardware report for 256M scope |
| Qwen3.5/3.6-MoE | Forces upstream PyTorch Gated DeltaNet reference on NPU | NPU_UNVERIFIED; functional candidate only |

The Qwen3.5/3.6 adapter leaves `cache_crop_rollback=False` and does not remove
the speculative-inference guard. FLA/Triton fast kernels are not assumed on
NPU. The 35B-A3B checkpoint must be budgeted by full weight size, not by its
active-parameter label.

## Device Placement And Parallelism

- Same-device teacher/drafter is the default.
- `target.device` and `train.device` may differ; online extraction returns
  features on the drafter device while hooks accept per-layer devices.
- `target.device_map` is accepted by the existing loader for regen/capture/
  online. The Qwen2.5-VL visual/language split passed on two NPUs. The loader
  rejects CPU/disk offload; eval rejects a sharded target.
- The visual-sharded trainer implements context and data parallelism over
  HCCL: CP=4/DP=1 and CP=2/DP=2 on 4 cards; CP=8/DP=1, CP=4/DP=2 and CP=2/DP=4
  on 8 cards. Equivalence vs dense is within BF16 limits (loss rel diff
  ≤ 3.15e-5, weight max abs ≤ 7.37e-5).
- There is no generic DDP training trunk. Teacher/drafter split or
  `device_map` must not be described as data parallelism. Cross-node (12-card)
  HCCL is blocked by the container network and is not claimed.

## Training State And Export

- BF16 drafter plus FP32 master parameters is preserved.
- Checkpoints record the training backend; a cross-backend resume requires
  `train.allow_cross_backend_resume=true` and is not an exact-parity claim.
- Exports record `drafter.attention_backend: sdpa` for portable serving and
  `drafter.training_attention_backend` for provenance. Loading an export does
  not require `torch_npu`.
- Phase 3 verified this end to end: an 8-card-trained Qwen3-VL-8B draft
  loaded and forwarded on macOS CPU in a venv without torch_npu
  (`torch_npu_imported: false`, output [1,16,4096] finite, 9.2 s).
- CPU and NPU floating-point results are not expected to be bitwise identical.
