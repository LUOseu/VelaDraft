# VelaServe on a single A800 80 GB

The A800 suite uses the formal-g0 native PAVB checkpoint and the Qwen3-VL-8B-Instruct assets from the matched A6000 campaign. Workload order and media selection are signed before launch. Natural EOS, greedy sampling and the original prompt families are preserved.

| Stage | Coverage |
| --- | --- |
| 0 | Nine long-context verification shapes in the SGLang environment, nine matching paged FA2 shapes in vLLM, and 16 page-envelope cases |
| 1 | Six isolated video arms at 16K C=1/2/4 and 32K, 64K and 128K C=1. Four analytical dialogue arms at 16K, 32K and 64K |
| 2 | Five image-concurrency arms, four official multi-turn Video-MME arms, and seven capacity and ablation arms at 8K, 16K and 32K |

The first analytical arm runs Triton AR and freezes its completed responses for subsequent engines. Each engine runs alone. A resumed dialogue replays earlier turns for cache state and keeps their previously recorded measurements. Fresh requests, aborted profiles, native OOM evidence, and device occupancy are recorded in the arm directory.

## Launch in GPU mode

The launcher checks the signed CPU preflight, the target and draft hashes, the idle device and the volume free space. The CUDA kernel comparisons are the first GPU work.

```bash
screen -dmS velaserve-a800 bash /root/autodl-tmp/velaserve-a800/repo/scripts/velaserve_suite/run_a800.sh --root /root/autodl-tmp/velaserve-a800 --suite full --mem-fraction 0.72
```

Use `--suite core` for stages 0 and 1. The same `--suite full` command can then resume through stage 2. The default 0.72 leaves extra workspace for high-resolution vision prefill. Use `--mem-fraction 0.80` to run an independent comparison with a larger static budget. Both settings use the same fraction across their arms, and each setting has its own result directory. `--no-image-stage-timing` disables optional decode-stage profiling in the image sweep and selects a separate result directory.

With the default fraction, benchmark records are under `results/mem-0.72-pcie/` or `results/mem-0.72-sxm/`, according to the reported A800 board. Each arm retains its native receipt and a per-case SHA-256 ledger. The run preserves completed receipts across restarts with identical inputs. An isolation violation marks the affected receipt so that it cannot be resumed as uncontaminated evidence.

## Cost inputs

The A800 80 GB PCIe and SXM boards are rated at **1,935** and **2,039 GB/s** respectively. The publication bandwidth floor uses the rated value. The image Roofline controller uses an effective prior of 85% of rated bandwidth and 78 effective TFLOP/s, which is 25% of the rated dense BF16 rate. These are initial planning values. CUDA-event and native timing receipts provide the measurements. [A800 specifications](https://lenovopress.lenovo.com/lp1813-thinksystem-nvidia-a800-pcie-gpu)

The CPU preflight validates the planned context, per-video geometry, chunk limits, package and native linkage contracts, and both memory-fraction configurations. The native serving tests use the installed runtime dependencies. The broad repository suite can use the repository-tested CPU PyTorch and Hugging Face packages with `--test-dependencies`. On memory-constrained containers the preflight runs all test files in sequential groups and isolates the multiprocess fixtures. Actual GPU memory admission, CUDA graph capture, and attained throughput are established by the GPU campaign.

On the PCIe deployment, FlashInfer 0.7.2 compiled its SM80 extension with the coherent system CUDA 12.8 toolkit. The launcher's `cuda-toolchain.sh` selected that compiler and its matching headers. Ninja came from the existing SGLang environment. The same script adds FlashInfer's bundled CCCL include paths for SGLang's sampling JIT. PyTorch and vLLM kept their pinned CUDA 13 builds.

## Measured PCIe kernels

These medians use 50 CUDA-event graph replays per operator. Triton decode has one query row per request, and the other operators have eight. The full grid covers 32K, 64K, and 128K prefixes at physical batch sizes 1, 4, and 8.

| Prefix | Batch | VelaVerify (µs) | Triton decode W1 (µs) | Triton extend (µs) | FlashInfer FA2 (µs) | vLLM paged FA2 (µs) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 1 | 118.784 | 258.048 | 2753.536 | 100.352 | 804.864 |
| 65,536 | 8 | 1521.664 | 1228.800 | 16659.456 | 1222.144 | 4262.912 |
| 131,072 | 8 | 3023.872 | 2447.360 | 33386.496 | 2404.352 | 8623.104 |

VelaVerify reached **1,420.44 effective GB/s** at 128K and batch 8, or **73.41%** of the rated **1,935 GB/s**. Effective bandwidth divides the unique visible K/V payload by replay time. The page-envelope kernel matched the gathered BF16 reference in all 16 cases and measured **2.61–4.87×** speedups against it on the A800.

## Long-context video at concurrency one

Values are median per-request native decode tokens/s across the four Video-MME clips at memory fraction 0.72. The 128K warmup OOMs below happened before measured requests.

| Arm | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: |
| SGLang Triton AR | 51.78 | 37.75 | 24.87 | Warmup OOM |
| SGLang FlashInfer AR | 68.41 | 61.02 | 50.69 | Warmup OOM |
| vLLM AR | 76.80 | 67.79 | 55.73 | 41.49 |
| Projected DFlash | 21.68 | 12.16 | 6.08 | Warmup OOM |
| VelaServe Triton | 77.70 | 70.60 | 57.12 | Warmup OOM |
| VelaServe FlashInfer | 80.20 | 76.06 | 62.51 | Warmup OOM |

At 64K, the vLLM and VelaServe FlashInfer client workloads took 104.648 s and 300.268 s respectively. The SGLang warmup failures at 128K came from a 4.20 GiB vision activation allocation. The higher 0.80 static budget was excluded from the measured comparison.

## Analytical shared-prefix dialogue

These native decode medians use six warm singleton turns per arm and visual length. The three comparison arms replay the fixed response history from the Triton AR run.

| Arm | 16K (tok/s) | 32K (tok/s) | 64K (tok/s) | Median 64K native service (ms) |
| --- | ---: | ---: | ---: | ---: |
| SGLang Triton AR | 51.06 | 37.45 | 24.39 | 5165.33 |
| vLLM AR | 76.73 | 67.82 | 55.73 | 2248.49 |
| VelaServe dynamic route | 82.66 | 74.40 | 57.65 | 2336.70 |
| VelaServe static route | 83.67 | 74.03 | 58.04 | 2390.45 |

All warm singleton queues stayed below 5 ms in the analytical dialogue. Four of six dynamic-route bursts and two of six static-route bursts met the same threshold. The largest burst queue p99 was 20.25 ms for dynamic routing and 19.92 ms for static routing.

## Natural-EOS held-out images

Content tokens/s across 96 requests per cell, with a 128-token output limit.

| Arm | C=1 | C=4 | C=8 | C=16 | C=32 | C=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang Triton AR | 68.07 | 191.91 | 275.90 | 364.43 | 433.00 | 474.83 |
| SGLang FlashInfer AR | 68.18 | 193.25 | 281.46 | 364.45 | 432.49 | 480.54 |
| vLLM AR | 78.29 | 247.50 | 385.02 | 550.58 | 688.52 | 772.63 |
| Projected DFlash | 92.52 | 213.70 | 278.70 | 326.40 | 355.51 | 360.70 |
| VelaServe Triton | 86.83 | 200.09 | 271.40 | 335.62 | 393.01 | 441.95 |

The VelaServe trace recorded zero full-width probes at physical batch size 32 or higher. It recorded 19 width-two probes at physical batch 32 in the C=32 workload and three in the C=64 workload.

## Official shared-prefix Video-MME dialogue

Native service is measured from scheduling to the last output token. Each context contributes 14 warm requests per arm, including two four-request bursts.

| Arm | Correct / scored | Median service at 16K (ms) | Median service at 32K (ms) | Largest case queue p99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| SGLang Triton AR | 14 / 24 | 291.75 | 449.77 | 2.58 |
| vLLM AR | 12 / 24 | 127.26 | 159.26 | 0.030 |
| VelaServe dynamic route | 14 / 24 | 161.19 | 309.20 | 10.51 |
| VelaServe static route | 14 / 24 | 200.91 | 283.53 | 6.02 |

Warm prefix fractions across the four arms ranged from 99.424% to 99.997%. Both VelaServe arms reported zero draft visual KV bytes. Dynamic routing used three or four distinct final page selections across the four turns of each clip and context. Static routing used one. Each VelaServe arm had one burst above 5 ms queue p99. The official panel uses short answers, so the analytical panel provides the longer decode comparison.

## KV capacity and component ablations

Each arm completed 24 requests per cell at 8K, 16K, and 32K with C=4, 8, and 12. All 63 cells completed without retractions. The table shows the 32K/C=12 cell for each arm.

| Arm | KV slots | Client tok/s | Queue p99 (s) | Client E2E p99 (s) | Mean target CUDA-event span (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGLang Triton AR | 291,792 | 6.15 | 159.44 | 338.17 | 36.93 |
| Projected DFlash | 260,096 | 5.23 | 161.56 | 463.34 | 315.23 |
| VelaServe Triton | 280,192 | 6.05 | 140.01 | 397.73 | 36.89 |
| VelaVerify disabled | 280,192 | 5.13 | 167.06 | 454.83 | 324.68 |
| VelaRoute disabled | 280,192 | 6.04 | 147.28 | 397.54 | 36.04 |
| VelaSchedule disabled | 280,192 | 6.05 | 141.56 | 398.48 | 36.81 |
| Text-only prefill disabled | 280,192 | 6.00 | 130.33 | 402.20 | 36.83 |

VelaServe retained 20,096 more KV slots than Projected DFlash. At 32K/C=12, all seven arms recorded zero goodput under the 30 s TTFT and 100 ms TPOT thresholds. In that cell, text-only prefill reduced auxiliary capture from 847,692 planned native rows to 61,260 text rows.
