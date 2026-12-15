<div align="center">
<img src="docs/assets/veladraft-hero.png" alt="VelaDraft — Unified Multimodal Speculative Decoding: Train, Optimize & Serve" width="920" />

[![CI](https://github.com/LUOseu/VelaDraft/actions/workflows/ci.yml/badge.svg)](https://github.com/LUOseu/VelaDraft/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/📖-Documentation-0b8a7e?style=flat)](docs/README.md)
[![Model Zoo](https://img.shields.io/badge/🤗%20Model%20Zoo-Official%20%26%20HF-4353f3?style=flat)](#-pretrained-checkpoints)
[![Hardware](https://img.shields.io/badge/Hardware-CUDA%20%7C%20Ascend%20NPU-12263a?style=flat)](docs/npu/README.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-12263a?style=flat)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache--2.0-12263a?style=flat)](LICENSE)

<p>
  <a href="#-overview">Overview</a> ·
  <a href="#-whats-new">What's New</a> ·
  <a href="#-supported-methods--targets">Supported Methods</a> ·
  <a href="#-pretrained-checkpoints">Model Zoo</a> ·
  <a href="#-serving--benchmarks">Benchmarks</a> ·
  <a href="#-getting-started">Getting Started</a>
</p>

<p><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>
</div>

---

## 📍 Overview

**VelaDraft** is an open-source framework for training, optimizing, and serving **multimodal speculative decoding** draft models for Vision-Language Models (VLMs). Unlike text-only speculators, multimodal workloads are dominated by long visual prefixes (high-res multi-image and long-video inputs), repeated frozen-target feature extraction, and visual KV-cache overhead under high concurrency.

VelaDraft addresses the full multimodal lifecycle through a flexible **train–serve co-design**:

- **Pluggable block-parallel drafter framework** — capture target features once, train across built-in or custom drafter families (`DrafterAlgorithm`) through a single unified CLI (`vlm-dflash`), and export self-describing checkpoints.
- **Long-context multimodal scaling** — sparse tri-split attention (`VelaAttn`), stationary-KV multi-GPU visual sharding (`Query-Exchange`), and shared-trunk on-policy distillation (`MM-SpecOPD`) scale cleanly from images to long-context videos.
- **Zero-KV adaptive serving** — borrow target visual KV in-place (**0 B** drafter visual KV) with Post-Attention Value Bridge (`PAVB`), isomorphic page-summary routing (`VelaRoute`), and CUDA-Graph adaptive verification (`VelaServe`) for **SGLang** and **vLLM**.

<p align="center">
  <img src="docs/assets/how-it-works.svg" alt="VelaDraft Architecture: Unified Multimodal Speculative Decoding with Train-Serve Co-Design" width="1000" />
</p>

> Check out our [**Documentation Index**](docs/README.md) or jump straight to [**Getting Started**](#-getting-started). (`VelaDraft` is the project name; the Python package and CLI command are `vlm-dflash`.)

---

## 🎉 What's New

- **[2026-12]** 🚀 **VelaDraft V2 Train–Serve Co-Design** — Landed `VelaAttn`, stationary-KV multi-GPU `Query-Exchange`, zero-KV `PAVB`, `VelaRoute`, and mixed-batch CUDA-Graph guards for `VelaServe`. On **8× A800 80GB NVLink**, 128K video training runs **`4.98×` faster** with **`−49.9%` VRAM** vs. Standard Context Parallel (`all_gather_kv`), and A6000 SGLang serving improves **`+41.1%`** (BS=16) and **`+37.6%`** (BS=32) with zero eager fallbacks.
- **[2026-10]** 🤗 **14 Community Checkpoints on Hugging Face** — Thanks to [@khazic](https://github.com/khazic) for training and releasing all seven drafters for **Qwen3.6-35B-A3B** (400K) and **Qwen3-VL-8B** (200K) (see [Pretrained Checkpoints](#-pretrained-checkpoints)).
- **[2026-10]** ⚡ **Ascend NPU Training Support** — All seven drafter families validated on Huawei Ascend 910B for BF16 offline training, token-exact evaluation, and export ([NPU Guide](docs/npu/README.md)).
- **[2026-10]** 🔥 **Qwen3.6-35B-A3B MoE Adapter** — Added partial-rotary `qwen3_5_moe` adapter for regeneration, feature capture, and dense drafter training ([#18](https://github.com/LUOseu/VelaDraft/pull/18)).

---

## ✨ Key Features

- **Flexible Drafter & Training Modes:** Register new block-parallel drafters via `DrafterAlgorithm` ([adding_an_algorithm.md](docs/adding_an_algorithm.md)) and seamlessly switch between reusable offline feature stores, online live host-RAM caching, and shared-trunk `MM-SpecOPD` continuation.
- **Long-Context Distributed Engine:** `VelaAttn` and stationary-KV `Query-Exchange` shard frozen visual prefixes across GPUs without all-gathering visual KV, paired with Top-K compacted teacher caches (`−45.8%` disk, bit-exact).
- **Zero-KV Borrowed Serving (`SGLang` / `vLLM`):** Reuses target visual KV pages in-place (`0 B` drafter visual KV) with `PAVB` value-space alignment, page-summary visual routing, bounded text-only ring KV pools, and Roofline CUDA-Graph adaptive draft budgets.
- **Standardized Contract & Cross-Hardware:** Every export bundles `target_contract.json`, `algorithm.json`, and checksums with strict token-exact verification, running across **NVIDIA CUDA** and **Huawei Ascend NPU**.

---

## 🔧 Supported Methods & Targets

Every built-in or custom drafter uses the same unified CLI entrypoint — no method-specific training scripts required:

```bash
vlm-dflash train --config configs/qwen3_vl_8b_2k.yaml --run-dir runs/qwen3vl_dflash
```

Currently built-in drafter families (extensible via [`DrafterAlgorithm`](docs/adding_an_algorithm.md)):

| Method | Description | Example Configs | Optimizations & Recipes |
| --- | --- | --- | --- |
| **[DFlash](https://arxiv.org/abs/2602.06036)** | Anchored block-parallel diffusion drafting | [Qwen2.5-VL-3B](configs/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/qwen3_vl_8b_2k.yaml) | `VelaAttn`, `Query-Exchange`, `PAVB`, [SpecOPD](https://arxiv.org/abs/2611.02846), [EDR](https://arxiv.org/abs/2610.10411) |
| **[DSpark](https://arxiv.org/abs/2607.05147)** | Confidence-scheduled semi-AR Markov drafting | [Qwen2.5-VL-3B](configs/dspark/qwen2_5_vl_3b_2k.yaml) / [Recipe](configs/dspark/qwen2_5_vl_3b_2k_recipe.yaml) / [Qwen3-VL-8B](configs/dspark/qwen3_vl_8b_reduced.yaml) | Verifier-KL + analytic confidence |
| **[Domino](https://arxiv.org/html/2605.29707v1)** | DFlash with causal GRU logit correction | [Qwen2.5-VL-3B](configs/domino/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/domino/qwen3_vl_8b_reduced.yaml) | Curriculum schedule |
| **[DFly](https://arxiv.org/abs/2607.25852)** | Layer fusion residual + hidden-state correction | [Qwen2.5-VL-3B](configs/dfly/qwen2_5_vl_3b_2k.yaml) / [2-Stage](configs/dfly/qwen2_5_vl_3b_2k_recipe.yaml) / [Qwen3-VL-8B](configs/dfly/qwen3_vl_8b_reduced.yaml) | [LK loss](https://arxiv.org/pdf/2602.23881), [D-PACE](https://arxiv.org/abs/2605.18810), e2e TV, row compaction |
| **[DFlare](https://arxiv.org/abs/2606.02091)** | Per-layer target feature fusion + separate context KV | [Qwen2.5-VL-3B](configs/dflare/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/dflare/qwen3_vl_8b_reduced.yaml) | Row compaction, full-vocab EDR/TV |
| **[JetSpec](https://arxiv.org/abs/2606.18394)** | Causal in-block attention + forward KL distillation | [Qwen2.5-VL-3B](configs/jetspec/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/jetspec/qwen3_vl_8b_reduced.yaml) | Forward KL + causal block mask |
| **[DFlash2](https://inco.ai/blog/dflash2/)** | Grouped dynamic causal conv + candidate selector *(exp.)* | [Qwen2.5-VL-3B](configs/dflash2/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/dflash2/qwen3_vl_8b_reduced.yaml) | Conditional candidate selector |
| **[P-EAGLE](docs/algorithms/peagle.md)** | Parallel proposals from shifted tokens and target features *(exp.)* | [Qwen2.5-VL-3B](configs/smoke_peagle.yaml) / [Qwen3-VL-8B](configs/smoke_peagle_qwen3_vl_8b.yaml) ([GPU smoke results and limitations](docs/algorithms/peagle.md#recorded-gpu-smoke)) | Offline forward KL, single image, sequential greedy verification |

**Supported Target VLMs & Accelerators** (extensible via `VLMAdapter`; full matrix in [SUPPORT_MATRIX.md](SUPPORT_MATRIX.md)):

| Target VLM | Adapter | Modalities & Training | Eval & Serving | Accelerators |
| --- | --- | --- | --- | --- |
| **Qwen3-VL-8B** | `qwen3_vl` | Image, multi-turn & long-context video (V2). P-EAGLE supports single-image, single-turn only | Token-exact + SGLang / vLLM | CUDA · Ascend NPU |
| **Qwen2.5-VL-3B** | `qwen25_vl` | Image & multi-turn (P-EAGLE is single-image, single-turn only) | Token-exact + HF / Bridge | CUDA · Ascend NPU |
| **Qwen3.6-35B-A3B (MoE)** | `qwen3_5_moe` | Partial RoPE capture, dense train & GDN OPD | Export ready *(hybrid rollback WIP)* | CUDA |
| **SmolVLM2-2.2B** | `smolvlm` | Single-image DFlash smoke | Token-exact smoke | CUDA |
| **Gemma 4 E4B-it** | `gemma4` | [Single-image offline DFlash training](configs/smoke_gemma4_e4b.yaml) | — | CUDA |

---

## 🤗 Pretrained Checkpoints

Download ready-to-evaluate drafters directly from GitHub Releases or Hugging Face, and run them with zero training:

| Collection | Target Models | Coverage | Link |
| --- | --- | --- | --- |
| **Official Model Zoo (`zoo-v0.3.*`)** | Qwen3-VL-8B, Qwen2.5-VL-3B | 9 verified archives (seven original methods + DFly 2-stage) | [docs/model-zoo.md](docs/model-zoo.md) |
| **Community HF — Qwen3.6-35B-A3B (400K)** | Qwen3.6-35B-A3B | [DFlash](https://huggingface.co/khazic/veladraft-qwen36-400k-dflash) · [DFlash2](https://huggingface.co/khazic/veladraft-qwen36-400k-dflash2) · [DSpark](https://huggingface.co/khazic/veladraft-qwen36-400k-dspark) · [DFly](https://huggingface.co/khazic/veladraft-qwen36-400k-dfly) · [DFlare](https://huggingface.co/khazic/veladraft-qwen36-400k-dflare) · [Domino](https://huggingface.co/khazic/veladraft-qwen36-400k-domino) · [JetSpec](https://huggingface.co/khazic/veladraft-qwen36-400k-jetspec) | By [@khazic](https://github.com/khazic) |
| **Community HF — Qwen3-VL-8B (200K)** | Qwen3-VL-8B | [DFlash](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dflash) · [DFlash2](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dflash2) · [DSpark](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dspark) · [DFly](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dfly) · [DFlare](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dflare) · [Domino](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-domino) · [JetSpec](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-jetspec) | By [@khazic](https://github.com/khazic) |

```bash
# Try a released checkpoint right away (reports AL, per-slot acceptance & token-exactness)
curl -fL -O https://github.com/LUOseu/VelaDraft/releases/download/zoo-v0.3.0/qwen25vl-3b-dflash.tar.gz
tar -xzf qwen25vl-3b-dflash.tar.gz
vlm-dflash demo --target "$VLM_DFLASH_TARGET" --drafter qwen25vl-3b-dflash
```

---

## ⚡ Serving & Benchmarks

VelaDraft exports self-describing draft bundles that plug into **SGLang** (`VelaServe` borrowed-KV worker) and **vLLM** (`vlm-dflash native-eval` paired E2E harness). See [Serving Bridge](docs/serving-bridge.md) and [Native Eval Protocol](docs/benchmark.md) for deployment flags.

<p align="center">
  <img src="docs/assets/veladraft-v2-highlights.svg" alt="VelaDraft V2 Verified Performance Highlights: 8x A800 128K training scaling, 0-KV Borrowed PAVB acceptance, and SGLang batched serving recovery" width="1000" />
</p>

| Benchmark | Baseline | VelaDraft V2 Result | Hardware & Protocol |
| --- | --- | --- | --- |
| **128K Video Training** (`Query-Exchange`) | Std CP (`all_gather_kv`) / FlexAttn / SDPA | **`173.1 ms`** (`4.98×` vs. Std CP · `9.85×` vs. FlexAttn · `14.12×` vs. SDPA), **`15.94 GiB`** (`−49.9%` VRAM) | 8× A800 80GB NVLink, Video-MME ([V2 Scale](docs/vela-v2-scale.md)) |
| **0-KV Borrowed Drafting** (`PAVB`) | Projected Top-128 (`1.50 MiB/img` draft visual KV) | **`AL 1.843`** vs. `1.814` (`+0.029`, **0 B** visual KV, 480/480 exact AR) | RTX A6000 48GB, 10K steps ([V2 Training](docs/vela-training.md)) |
| **SGLang Batched Serving** (`VelaServe`) | Pre-guard mixed-batch worker | **`309 tok/s`** (`+41.1%` @ BS=16), **`402 tok/s`** (`+37.6%` @ BS=32), **`505 tok/s`** (`0` eager @ BS=64) | RTX A6000 48GB ([Serving Bridge](docs/serving-bridge.md)) |
| **Shared-Trunk OPD & Teacher Cache** | Serial branch scoring / uncompressed cache | **`5.36×–9.92×`** branch scoring · **`−45.8%`** disk (Top-128 cache, 500/500 bit-exact) | RTX 4090 / A6000 ([V2 Training](docs/vela-training.md)) |

> Full acceptance tables across built-in methods and reproducible protocols live in [BENCHMARKS.md](BENCHMARKS.md).

---

## 🚀 Getting Started

### Installation

```bash
git clone https://github.com/LUOseu/VelaDraft.git && cd VelaDraft
python -m venv .venv && source .venv/bin/activate
pip install -e ".[tested]"
```

### Verify Environment & Run First Smoke

```bash
# Download a local target once (prefix HF_ENDPOINT=https://hf-mirror.com if needed)
export VLM_DFLASH_TARGET="$PWD/assets/models/Qwen2.5-VL-3B-Instruct"
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir "$VLM_DFLASH_TARGET"

# Check environment & resolved target contract
vlm-dflash doctor --target "$VLM_DFLASH_TARGET"

# End-to-end smoke: prepare → regen → capture → train → eval → export
vlm-dflash train-demo --target "$VLM_DFLASH_TARGET" --steps 80
```

### Train on Your Own Data & Common Workflows

```bash
# 1. Train from a ShareGPT/QA JSONL + image directory
python examples/train_from_jsonl.py \
  --target "$VLM_DFLASH_TARGET" \
  --jsonl data/rows.jsonl --images-dir data/images \
  --limit 32 --steps 60

# 2. Reuse one feature capture to compare multiple drafters
python examples/reuse_features_compare.py \
  --target "$VLM_DFLASH_TARGET" \
  --jsonl data/rows.jsonl --images-dir data/images --steps 20

# 3. Online live extraction with bounded host-RAM cache
vlm-dflash train --config configs/dfly/qwen2_5_vl_3b_2k.yaml --mode online \
  --run-dir runs/dfly_online --set train.online_feature_cache_gb=8

# 4. V2 on-policy continuation (Shared-Trunk MM-SpecOPD)
vlm-dflash train-opd --config CONFIG --dataset-run PREPARED_RUN \
  --checkpoint DFLASH_WEIGHTS --run-dir runs/opd_v2 --steps 24 \
  --objective on_policy_tv --teacher-mode tree --anchors 4 --branches 2
```

### Documentation Map

| Guide | What You'll Find |
| --- | --- |
| [Getting Started](docs/getting-started.md) · [Data Format](docs/data.md) | Full setup, JSONL schemas, multi-turn supervision & [Troubleshooting](docs/troubleshooting.md) |
| [Training](docs/training.md) · [Online Mode](docs/online-training.md) | Feature reuse, host-RAM cache policies, recipes & [Algorithm Docs](docs/algorithms/) |
| [V2 Training](docs/vela-training.md) · [V2 Scale Playbook](docs/vela-v2-scale.md) | `VelaAttn`, multi-GPU `Query-Exchange`, `PAVB`, `MM-SpecOPD` & long-video runs |
| [Serving Bridge](docs/serving-bridge.md) · [Benchmarks](BENCHMARKS.md) · [NPU Guide](docs/npu/README.md) | SGLang / vLLM deployment, native E2E eval, Ascend NPU setup & [Reference](docs/REFERENCE.md) |

---

## 🙏 Acknowledgements

VelaDraft builds upon and is inspired by outstanding open-source speculative decoding projects across the community, including [SGLang SpecForge](https://github.com/sgl-project/SpecForge), [vLLM Speculators](https://github.com/vllm-project/speculators), [NVIDIA NeMo Automodel](https://github.com/NVIDIA-NeMo/Automodel), [Tencent AngelSpec](https://github.com/Tencent/AngelSpec), and [Z Lab DFlash](https://github.com/z-lab/dflash). Special thanks to [@khazic](https://github.com/khazic) for contributing the Qwen3.6-35B-A3B adapter and open-sourcing 14 trained checkpoint repositories.

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [ROADMAP.md](ROADMAP.md). Licensed under **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE), [UPSTREAM_AUDIT.md](UPSTREAM_AUDIT.md)).

---

## 📃 Citation

If you find VelaDraft helpful in your research or engineering projects, please consider citing it:

```bibtex
@misc{veladraft2026,
  author = {Luo,Yihan}
  title  = {VelaDraft: Unified Multimodal Speculative Decoding — Train, Optimize & Serve},
  year   = {2026},
  url    = {https://github.com/LUOseu/VelaDraft}
}
```

---

<p align="center">
  <sub><strong>Why “Vela”?</strong> Vela means sail &mdash; and names the constellation.<br />
  A lightweight drafter rides the visual context the target model provides.</sub>
</p>
