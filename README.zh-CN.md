<div align="center">
<img src="docs/assets/veladraft-hero.png" alt="VelaDraft — 统一多模态投机解码训推框架" width="920" />

[![CI](https://github.com/LUOseu/VelaDraft/actions/workflows/ci.yml/badge.svg)](https://github.com/LUOseu/VelaDraft/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/📖-文档首页-0b8a7e?style=flat)](docs/README.md)
[![Model Zoo](https://img.shields.io/badge/🤗%20模型库-官方与社区-4353f3?style=flat)](#-预训练模型)
[![Hardware](https://img.shields.io/badge/Hardware-CUDA%20%7C%20Ascend%20NPU-12263a?style=flat)](docs/npu/README.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-12263a?style=flat)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache--2.0-12263a?style=flat)](LICENSE)

<p>
  <a href="#-项目概述">概述</a> ·
  <a href="#-最新动态">最新动态</a> ·
  <a href="#-支持的算法与模型">支持算法</a> ·
  <a href="#-预训练模型">模型下载</a> ·
  <a href="#-推理与基准性能">基准性能</a> ·
  <a href="#-快速开始">快速开始</a>
</p>

<p><a href="README.md">English</a> · <strong>简体中文</strong></p>
</div>

---

## 📍 项目概述

**VelaDraft** 是面向多模态大模型（VLM）的开源**投机解码训推一体化框架**。与纯文本投机解码不同，多模态场景的核心瓶颈在于长视觉前缀（高分辨率多图与长视频）、冻结目标模型特征的重复提取，以及高并发推理下的视觉 KV 显存开销。

VelaDraft 通过灵活可扩展的**训推协同设计（Train–Serve Co-Design）**打通多模态投机解码全链路：

- **可插拔的块并行草稿框架** — 一次捕获目标特征即可跨算法复用，内置主流块并行草稿家族并支持通过 `DrafterAlgorithm` 灵活扩展，统一通过 `vlm-dflash` 完成训练、无损校验与自描述导出。
- **长上下文多模态训练扩展** — 结合三段稀疏视觉注意力（`VelaAttn`）、固定 KV 多卡视觉分片（`Query-Exchange`）与共享视觉主干 On-Policy 蒸馏（`MM-SpecOPD`），从单图平滑扩展至长上下文视频训练。
- **零视觉 KV 自适应推理** — 原地复用目标模型视觉 KV（草稿私有视觉 KV 严格 **0 B**），通过注意力后值空间桥接（`PAVB`）、训推同构页摘要路由（`VelaRoute`）与 CUDA-Graph 自适应验证（`VelaServe`）接入 **SGLang** 与 **vLLM**。

<p align="center">
  <img src="docs/assets/how-it-works.svg" alt="VelaDraft 架构图：统一多模态投机解码训推协同设计" width="1000" />
</p>

> 浏览完整[**文档索引**](docs/README.md)或直接跳转到[**快速开始**](#-快速开始)。（`VelaDraft` 是项目名；安装后的 Python 包与命令行入口为 `vlm-dflash`。）

---

## 🎉 最新动态

- **[2026-12]** 🚀 **VelaDraft V2 训推协同发布** — 落地 `VelaAttn`、固定 KV 多卡 `Query-Exchange`、零视觉 KV `PAVB`、`VelaRoute` 与 `VelaServe` 混合批 CUDA-Graph 保护机制。在 **8× A800 80GB NVLink** 上，128K 长视频训练较标准 Context Parallel（`all_gather_kv`）提速 **`4.98×`**、显存降低 **`49.9%`**；A6000 上 SGLang 批处理吞吐在 BS=16 / 32 分别提升 **`+41.1%`** / **`+37.6%`** 且零 eager 回退。
- **[2026-10]** 🤗 **Hugging Face 社区开源 14 个预训练权重** — 感谢 [@khazic](https://github.com/khazic) 基于 VelaDraft 训练并分享 **Qwen3.6-35B-A3B**（400K）与 **Qwen3-VL-8B**（200K）全套 7 种草稿模型（见[预训练模型](#-预训练模型)）。
- **[2026-10]** ⚡ **新增昇腾 Ascend NPU 支持** — 全部 7 种草稿家族均已在昇腾 910B 上完成 BF16 离线训练、逐 token 一致性评测与导出验证（[NPU 指南](docs/npu/README.md)）。
- **[2026-10]** 🔥 **新增 Qwen3.6-35B-A3B MoE 适配器** — 接入 partial rotary `qwen3_5_moe` 适配器，支持回答生成、特征捕获与 dense 草稿训练（[#18](https://github.com/LUOseu/VelaDraft/pull/18)）。

---

## ✨ 核心特性

- **可扩展的算法插件与训练模式：** 通过 `DrafterAlgorithm`（[新增算法指南](docs/adding_an_algorithm.md)）灵活接入新草稿结构，并在离线复用特征库、在线主机内存缓存与共享主干 `MM-SpecOPD` 续训之间无缝切换。
- **长上下文分布式训练引擎：** `VelaAttn` 与固定 KV `Query-Exchange` 在多卡间对只读视觉前缀进行分片计算而无需 `all_gather` 视觉 KV，配合 Top-K 压紧教师缓存（节省 `45.8%` 磁盘且位级一致）。
- **零视觉 KV 借用推理（`SGLang` / `vLLM`）：** 原地借用目标模型视觉 KV 页（`0 B` 草稿视觉 KV），结合 `PAVB` 值空间对齐、页摘要路由、有界纯文本环形 KV 池与 Roofline CUDA-Graph 自适应草稿预算。
- **标准化契约与跨硬件支持：** 每次导出自动附带 `target_contract.json`、`algorithm.json` 与校验和，严格通过贪心逐 token 一致性校验，支持 **NVIDIA CUDA** 与 **昇腾 Ascend NPU**。

---

## 🔧 支持的算法与模型

所有内置及自定义草稿算法共用同一个命令行训练入口，无需维护各方法独立的训练脚本：

```bash
vlm-dflash train --config configs/qwen3_vl_8b_2k.yaml --run-dir runs/qwen3vl_dflash
```

当前内置草稿家族（可通过 [`DrafterAlgorithm`](docs/adding_an_algorithm.md) 持续扩展）：

| 算法 | 核心机制 | 示例配置 | 优化与配方 |
| --- | --- | --- | --- |
| **[DFlash](https://arxiv.org/abs/2602.06036)** | 锚定块并行掩码扩散草稿 | [Qwen2.5-VL-3B](configs/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/qwen3_vl_8b_2k.yaml) | `VelaAttn`、`Query-Exchange`、`PAVB`、[SpecOPD](https://arxiv.org/abs/2611.02846)、[EDR](https://arxiv.org/abs/2610.10411) |
| **[DSpark](https://arxiv.org/abs/2607.05147)** | 置信度调度半自回归 Markov 草稿 | [Qwen2.5-VL-3B](configs/dspark/qwen2_5_vl_3b_2k.yaml) / [配方版](configs/dspark/qwen2_5_vl_3b_2k_recipe.yaml) / [Qwen3-VL-8B](configs/dspark/qwen3_vl_8b_reduced.yaml) | Verifier-KL + 解析置信度头 |
| **[Domino](https://arxiv.org/html/2605.29707v1)** | DFlash + 因果 GRU Logit 修正 | [Qwen2.5-VL-3B](configs/domino/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/domino/qwen3_vl_8b_reduced.yaml) | 课程学习调度 |
| **[DFly](https://arxiv.org/abs/2607.25852)** | 融合残差 + 隐状态修正 | [Qwen2.5-VL-3B](configs/dfly/qwen2_5_vl_3b_2k.yaml) / [两阶段配方](configs/dfly/qwen2_5_vl_3b_2k_recipe.yaml) / [Qwen3-VL-8B](configs/dfly/qwen3_vl_8b_reduced.yaml) | [LK loss](https://arxiv.org/pdf/2602.23881)、[D-PACE](https://arxiv.org/abs/2605.18810)、端到端 TV、行压缩 |
| **[DFlare](https://arxiv.org/abs/2606.02091)** | 逐层目标特征融合 + 独立上下文 KV | [Qwen2.5-VL-3B](configs/dflare/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/dflare/qwen3_vl_8b_reduced.yaml) | 行压缩、全词表 EDR/TV |
| **[JetSpec](https://arxiv.org/abs/2606.18394)** | 块内因果注意力 + Forward KL 蒸馏 | [Qwen2.5-VL-3B](configs/jetspec/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/jetspec/qwen3_vl_8b_reduced.yaml) | Forward KL + 块内因果掩码 |
| **[DFlash2](https://inco.ai/blog/dflash2/)** | 分组动态因果卷积 + 候选选择器 *（实验性）* | [Qwen2.5-VL-3B](configs/dflash2/qwen2_5_vl_3b_2k.yaml) / [Qwen3-VL-8B](configs/dflash2/qwen3_vl_8b_reduced.yaml) | 条件候选选择器 |
| **[P-EAGLE](docs/algorithms/peagle.md)** | 将错位对齐的 token 和目标模型特征用于并行预测（实验性） | [Qwen2.5-VL-3B](configs/smoke_peagle.yaml) / [Qwen3-VL-8B](configs/smoke_peagle_qwen3_vl_8b.yaml)（[小规模 GPU 验证及局限](docs/algorithms/peagle.md#recorded-gpu-smoke)） | 单图单轮、离线前向 KL 蒸馏、逐 token 贪心验证 |

**支持的目标 VLM 与硬件后端**（可通过 `VLMAdapter` 扩展新模型；完整矩阵见 [SUPPORT_MATRIX.md](SUPPORT_MATRIX.md)）：

| 目标模型家族 | 适配器 | 模态与训练支持 | 评测与推理 | 硬件后端 |
| --- | --- | --- | --- | --- |
| **Qwen3-VL-8B** | `qwen3_vl` | 图文、多轮与长上下文视频（P-EAGLE 仅限单图单轮） | 逐 token 一致 + SGLang / vLLM | CUDA · Ascend NPU |
| **Qwen2.5-VL-3B** | `qwen25_vl` | 图文与多轮（P-EAGLE 仅限单图单轮） | 逐 token 一致 + HF / Bridge | CUDA · Ascend NPU |
| **Qwen3.6-35B-A3B（MoE）** | `qwen3_5_moe` | Partial RoPE 捕获、dense 训练与 GDN OPD | 支持导出 *（混合状态回滚开发中）* | CUDA |
| **SmolVLM2-2.2B** | `smolvlm` | 单图 DFlash smoke | 逐 token 一致 smoke | CUDA |
| **Gemma 4 E4B-it** | `gemma4` | [单图 DFlash 离线训练](configs/smoke_gemma4_e4b.yaml) | — | CUDA |

---

## 🤗 预训练模型

可直接下载官方发布或社区共享的草稿权重，无需重新训练即可开箱体验：

| 权重集合 | 目标模型 | 覆盖范围 | 入口 |
| --- | --- | --- | --- |
| **官方模型库（`zoo-v0.3.*`）** | Qwen3-VL-8B、Qwen2.5-VL-3B | 9 个已验证归档（原有七种方法 + DFly 两阶段配方） | [docs/model-zoo.md](docs/model-zoo.md) |
| **社区 HF — Qwen3.6-35B-A3B（400K）** | Qwen3.6-35B-A3B | [DFlash](https://huggingface.co/khazic/veladraft-qwen36-400k-dflash) · [DFlash2](https://huggingface.co/khazic/veladraft-qwen36-400k-dflash2) · [DSpark](https://huggingface.co/khazic/veladraft-qwen36-400k-dspark) · [DFly](https://huggingface.co/khazic/veladraft-qwen36-400k-dfly) · [DFlare](https://huggingface.co/khazic/veladraft-qwen36-400k-dflare) · [Domino](https://huggingface.co/khazic/veladraft-qwen36-400k-domino) · [JetSpec](https://huggingface.co/khazic/veladraft-qwen36-400k-jetspec) | 由 [@khazic](https://github.com/khazic) 分享 |
| **社区 HF — Qwen3-VL-8B（200K）** | Qwen3-VL-8B | [DFlash](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dflash) · [DFlash2](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dflash2) · [DSpark](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dspark) · [DFly](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dfly) · [DFlare](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dflare) · [Domino](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-domino) · [JetSpec](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-jetspec) | 由 [@khazic](https://github.com/khazic) 分享 |

```bash
# 三行命令直接体验已发布权重（自动报告接受长度 AL、逐位置接受率与逐 token 一致性）
curl -fL -O https://github.com/LUOseu/VelaDraft/releases/download/zoo-v0.3.0/qwen25vl-3b-dflash.tar.gz
tar -xzf qwen25vl-3b-dflash.tar.gz
vlm-dflash demo --target "$VLM_DFLASH_TARGET" --drafter qwen25vl-3b-dflash
```

---

## ⚡ 推理与基准性能

VelaDraft 导出的自描述草稿包可直接接入 **SGLang**（`VelaServe` 借用视觉 KV Worker）与 **vLLM**（`vlm-dflash native-eval` 配对端到端评测）。部署参数详见 [Serving Bridge](docs/serving-bridge.md) 与 [原生评测协议](docs/benchmark.md)。

<p align="center">
  <img src="docs/assets/veladraft-v2-highlights.svg" alt="VelaDraft V2 实测亮点：8× A800 128K 长视频训练、0-KV 借用 PAVB 接受长度与 SGLang 高并发吞吐恢复" width="1000" />
</p>

| 基准项 | 对比基线 | VelaDraft V2 实测结果 | 硬件与协议 |
| --- | --- | --- | --- |
| **128K 长视频训练**（`Query-Exchange`） | Std CP（`all_gather_kv`）/ FlexAttn / SDPA | **`173.1 ms`**（较 Std CP 快 `4.98×` · FlexAttn 快 `9.85×` · SDPA 快 `14.12×`），显存 **`15.94 GiB`**（`−49.9%`） | 8× A800 80GB NVLink，Video-MME（[V2 扩展手册](docs/vela-v2-scale.md)） |
| **0-KV 借用草稿**（`PAVB`） | Projected Top-128（`1.50 MiB/图` 私有视觉 KV） | **`AL 1.843`** vs. `1.814`（`+0.029`，**0 B** 视觉 KV，480/480 严格等价 AR） | RTX A6000 48GB，10K 步（[V2 训练文档](docs/vela-training.md)） |
| **SGLang 高并发推理**（`VelaServe`） | 优化前混合批 Worker | **`309 tok/s`**（BS=16 `+41.1%`）、**`402 tok/s`**（BS=32 `+37.6%`）、**`505 tok/s`**（BS=64 零 eager） | RTX A6000 48GB（[Serving Bridge](docs/serving-bridge.md)） |
| **共享主干 OPD 与教师缓存** | 串行分支打分 / 未压缩缓存 | **`5.36×–9.92×`** 分支打分提速 · Top-128 缓存节省 **`45.8%`** 落盘（500/500 位级一致） | RTX 4090 / A6000（[V2 训练文档](docs/vela-training.md)） |

> 各内置算法的详细接受率与复现协议记录见 [BENCHMARKS.md](BENCHMARKS.md)。

---

## 🚀 快速开始

### 环境安装

```bash
git clone https://github.com/LUOseu/VelaDraft.git && cd VelaDraft
python -m venv .venv && source .venv/bin/activate
pip install -e ".[tested]"
```

### 环境自检与首个端到端 Demo

```bash
# 准备本地目标模型（网络受限时可在前面加 HF_ENDPOINT=https://hf-mirror.com）
export VLM_DFLASH_TARGET="$PWD/assets/models/Qwen2.5-VL-3B-Instruct"
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir "$VLM_DFLASH_TARGET"

# 检查环境与目标模型契约
vlm-dflash doctor --target "$VLM_DFLASH_TARGET"

# 跑通完整链路：prepare → regen → capture → train → eval → export
vlm-dflash train-demo --target "$VLM_DFLASH_TARGET" --steps 80
```

### 训练自有数据与常用工作流

```bash
# 1. 基于自有图文 JSONL 与图片目录启动训练
python examples/train_from_jsonl.py \
  --target "$VLM_DFLASH_TARGET" \
  --jsonl data/rows.jsonl --images-dir data/images \
  --limit 32 --steps 60

# 2. 复用一次特征捕获，快速对比多种草稿算法
python examples/reuse_features_compare.py \
  --target "$VLM_DFLASH_TARGET" \
  --jsonl data/rows.jsonl --images-dir data/images --steps 20

# 3. 在线实时特征提取（配合有界主机内存缓存）
vlm-dflash train --config configs/dfly/qwen2_5_vl_3b_2k.yaml --mode online \
  --run-dir runs/dfly_online --set train.online_feature_cache_gb=8

# 4. V2 On-Policy 续训（共享视觉主干 MM-SpecOPD）
vlm-dflash train-opd --config CONFIG --dataset-run PREPARED_RUN \
  --checkpoint DFLASH_WEIGHTS --run-dir runs/opd_v2 --steps 24 \
  --objective on_policy_tv --teacher-mode tree --anchors 4 --branches 2
```

### 文档速查

| 文档主题 | 涵盖内容 |
| --- | --- |
| [入门指南](docs/getting-started.md) · [数据格式](docs/data.md) | 完整安装、JSONL 格式、多轮对话监督与[排障手册](docs/troubleshooting.md) |
| [训练文档](docs/training.md) · [Online 模式](docs/online-training.md) | 特征复用、内存缓存策略、训练配方与[各算法说明](docs/algorithms/) |
| [V2 训练文档](docs/vela-training.md) · [V2 扩展手册](docs/vela-v2-scale.md) | `VelaAttn`、多卡 `Query-Exchange`、`PAVB`、`MM-SpecOPD` 与长视频训练 |
| [Serving Bridge](docs/serving-bridge.md) · [基准结果](BENCHMARKS.md) · [NPU 指南](docs/npu/README.md) | SGLang / vLLM 接入、原生评测协议、昇腾 NPU 部署与[实现参考](docs/REFERENCE.md) |

---

## 🙏 致谢

VelaDraft 受益于开源社区在投机解码方向的诸多优秀工作，包括 [SGLang SpecForge](https://github.com/sgl-project/SpecForge)、[vLLM Speculators](https://github.com/vllm-project/speculators)、[NVIDIA NeMo Automodel](https://github.com/NVIDIA-NeMo/Automodel)、[Tencent AngelSpec](https://github.com/Tencent/AngelSpec) 与 [Z Lab DFlash](https://github.com/z-lab/dflash)。特别感谢 [@khazic](https://github.com/khazic) 贡献 Qwen3.6-35B-A3B 适配器并开源 14 个预训练权重仓库。

欢迎提交 PR、复现实验或接入新算法与目标模型，详见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [ROADMAP.md](ROADMAP.md)。本项目基于 **Apache-2.0** 协议开源（[LICENSE](LICENSE)、[NOTICE](NOTICE)、[UPSTREAM_AUDIT.md](UPSTREAM_AUDIT.md)）。

---

## 📃 引用

如果 VelaDraft 对你的研究或工程项目有所帮助，欢迎引用：

```bibtex
@misc{veladraft2026,
  title  = {VelaDraft: Unified Multimodal Speculative Decoding — Train, Optimize & Serve},
  year   = {2026},
  url    = {https://github.com/LUOseu/VelaDraft}
}
```

---

<p align="center">
  <sub><strong>为什么叫 “Vela”？</strong> Vela 意为帆，也是一座星座的名字。<br />
  轻量草稿模型借助目标模型提供的视觉上下文乘风前行。</sub>
</p>
