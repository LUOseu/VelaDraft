# AGENTS.md — VelaDraft V2 论文四主表集群评测手册（3–4 Nodes × 8× H100/A100 80GB）

> **给执行 Agent 与借卡同学的定位说明**：本文件只写清楚 **Codebase 位置、模型与数据、运行环境、直接启动命令、以及 4 张最终主表的验收口径**。所有实验基于仓库已合入的正式代码执行；禁止静默降级、禁止伪造未跑结果、禁止改写主表公平口径。消融实验不在本轮范围。

---

## 1. Codebase 位置与入口清点

- **GitHub 仓库**：`https://github.com/LUOseu/VelaDraft`
- **当前已审查基线**：`origin/main` @ `59add71`（已合入 PR #48 / #49 / #50）。
- **核心代码目录与直接可用入口**：

| 用途 | 仓库内路径 | 对应主表 |
|---|---|---|
| 环境与目标模型预检 | `vlm_dflash/cli.py` (`python -m vlm_dflash doctor`) | 全表 Preflight |
| SGLang 端到端推理压测（AR / DFlash / VelaDraft V2、图像与长视频） | `scripts/benchmark_native_visual_sglang.py` | Table 1 (Panel A & B) |
| vLLM 原生 AR 端到端对照 | `scripts/benchmark_native_visual_vllm.py` / `scripts/run_qwen36_a100_benchmarks.sh` | Table 1 (Panel A) |
| 确定性逐 token 一致性审计（FP32 / Deterministic Triton） | `scripts/audit_native_verifier.py` | Table 1 & Table 2 |
| SGLang 权重导出与桥接 | `scripts/export_sglang_draft.py` | Table 1 & Table 2 |
| 同起点配对训练与 480+ 留出集终评（SpecForge Ref vs VelaDraft V2） | `scripts/run_p0_borrowed_pair.py`、`vlm_dflash/cli.py` (`train-opd`) | Table 2 |
| 长视频特征捕获（32K / 64K / 128K / 256K） | `scripts/capture_video_features.py`、`scripts/sample_video_frames.py` | Table 2 & Table 3 |
| 单机 8 卡 & 多机 2D (`CP × DP`) 长视频分布式训练 | `scripts/train_visual_sharded.py`、`scripts/run_visual_sharded_matrix.py` | Table 3 (Panel A & B) |
| 端到端 Time-to-Quality & 紧凑共享缓存统计 | `scripts/p0_time_to_quality.py`、`scripts/prepare_p0_assets.py` | Table 4 |

本交接入口为 `scripts/run_vela_v2_cluster_eval.sh`。启动前固定合入本交接 PR 后的 SHA，在运行盘上保存输入清单、配置与模型/数据摘要。表格中的目标规模是验收协议。

## 2. 模型与权重（启动前冻结 Revision & SHA-256）

| 角色 | Hugging Face Repo / 来源 | 精度与并行策略 | 备注 |
|---|---|---|---|
| **Target 1 (Dense)** | `Qwen/Qwen3-VL-8B-Instruct` | 完整 BF16；推理默认 **单卡 TP1** | 主力 Dense VLM |
| **Target 2 (MoE)** | `Qwen/Qwen3.6-35B-A3B` | 完整 BF16；80GB 卡推理首选 **单卡 TP1**\* | 参考冻结 revision `995ad96eacd98c81ed38be0c5b274b04031597b0`（运行前复核） |
| **Ref Draft 1 (8B)** | `khazic/veladraft-qwen3vl8b-200k-dflash` 或 Table 2 同起点满训 Projected 权重 | BF16 | Table 1 `SGLang + DFlash (Static K=5)` 基线 |
| **Ref Draft 2 (35B)** | `khazic/veladraft-qwen36-400k-dflash` 或 Table 2 同起点满训 Projected 权重 | BF16 | Table 1 35B MoE 基线 |
| **VelaDraft V2 Draft** | Table 2 同起点、同数据、同步数训出的 0-KV Borrowed Plain PAVB 权重 | BF16；草稿私有视觉 KV = **0 B** | 8B 借用层 `[17, 25, 33]`；35B-A3B 仅从其 full-attention 层借用 |

*\*显存硬红线：80GB H100/A100 上推理首选单卡 TP1 完整 BF16。若 35B-A3B 在高并发/长上下文下确实触发 OOM，必须停止并记录真实峰值显存后再统一切换 TP2（AR 与所有 SD 臂保持完全相同的 TP），**严禁静默对任一方法量化、CPU offload 或裁剪输入**。*

---

## 3. 数据集与零泄漏规则

所有数据均下载并缓存在集群高速本地盘或共享 NVMe（**禁止使用个人笔记本中转**）；运行前将每个数据集的 repo revision、文件清单和 SHA-256 写入 `manifest.json`。

| 用途 | 数据集 / 来源 | 规模与切分规则 |
|---|---|---|
| **训练 · 图像池** | G2 图像训练池（`scripts/prepare_g0_training_pool.py` / `scripts/prepare_g2_training_pool.py`） | 当前 G2 入口支持 50K–67K 图像；与留出集图像 hash 严格去重 |
| **训练 · 长视频池** | `ttgeng233/LongVALE`（Hugging Face） | 锁定 2,000 段训练视频；启动前校验与 `LongVideoBench` val+test **0 重叠** |
| **留出评测 · 图像（Table 1 & 2）** | `OCRBench`、`ChartQA`、`DocVQA`、`ALLaVA`（当前三面板可用 `scripts/prepare_slot_oracle_panels.py` 和 `scripts/prepare_benchmark.py` 准备） | Table 2 质量终评固定全量留出集（至少 480+ 图）；Table 1 压测固定同一 64–256 图面板 |
| **留出评测 · 长视频（Table 1, 2, 3）** | `Video-MME`（v1 官方 parquet + 视频）& `LongVideoBench`（val/test） | 统一采样到 `32K / 64K / 128K / 256K` 视觉 token 档位（固定帧率/分辨率 `448×672` 或 `384×704`，AR 与 SD 完全一致） |

---

## 4. 环境配置与 3–4 节点集群排班

### 4.1 软件环境（每节点一致）
- **OS / 硬件**：Linux x86_64，3–4 节点 × 8× H100 80GB 或 A100 80GB（NVLink 机内互联 + InfiniBand/RoCE 机间互联）。
- **核心依赖**（建议用独立虚拟环境/容器，避免污染宿主机全局环境）：
  - Python `3.11` 或 `3.12`，CUDA `12.4+` / `13.0`（匹配宿主机驱动，**严禁擅自升级宿主机驱动**）
  - PyTorch `2.6+`（含 `FlexAttention` 与 NCCL）、Triton `3.2+`
  - 推理环境 A（主力）：`sglang==0.5.23` + `flashinfer`（用于 Table 1 的 SGLang AR / DFlash / VelaDraft V2）
  - 推理环境 B（独立 venv，可选防依赖冲突）：`vllm`（用于 Table 1 的 `vLLM (Native AR)` 对照及 35B MoE vLLM 路径）
- **下载加速环境变量**（若集群在国内网络环境）：
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
  export HF_HOME=/data/hf_cache          # 指向集群高速大盘
  export TRITON_CACHE_DIR=/tmp/triton_cache
  export TOKENIZERS_PARALLELISM=false
  ```

### 4.2 3 节点（24 卡）推荐并行调度（4 节点同理）
1. **阶段 0（全部节点，~15 分钟）**：环境拉齐、模型/数据落盘、单卡 `doctor` 预检、单步 smoke 验证。
2. **阶段 1（Node 0 + 1 + 2 联合，~2–3 小时）**：优先跑完 **Table 3 Panel B（1 / 2 / 3 节点多机 `CP × DP` 扩展）**，跑完立刻解除多机联调锁定。
3. **阶段 2（3 个节点拆开完全并行，互不抢卡/互不干扰计时）**：
   - **Node 0（8 卡）**：跑 **Table 2**（`Qwen3-VL-8B` & `Qwen3.6-35B-A3B` 同起点满训配对与留出集 480+ 图/视频终评）与 **Table 4**（Time-to-Quality 端到端缓存/时长/卡时记录）；
   - **Node 1（8 卡）**：跑 **Table 3 Panel A**（单机 8 卡 `32K / 64K / 128K / 256K` 真实长视频四基线对照）；
   - **Node 2（按单卡独立 lane 隔离）**：待 Table 2 收敛配对权重产出后（或先用现成 `khazic` 权重跑同权重引擎预演），跑 **Table 1 Panel A & B**（严格独占单卡计时，限制每 lane `OMP_NUM_THREADS=4`，避免磁盘/CPU 抖动干扰延迟）。

---

## 5. 集群一键入口

### 5.1 固定 checkout 和预检

在每个调度分配内操作。给计时 lane 独享 GPU，保留调度器设置的 `CUDA_VISIBLE_DEVICES`，在启动前核对 GPU 占用和本地盘容量。

```bash
export OUT_DIR="$WORK_ROOT/runs/$RUN_ID"
mkdir -p "$OUT_DIR"
git checkout --detach "$PINNED_COMMIT"
git rev-parse HEAD > "$OUT_DIR/git_sha.txt"
nvidia-smi topo -m > "$OUT_DIR/topo.txt"
export VELA_CLUSTER_PYTHON="$TRAIN_PYTHON"
export VELA_CLUSTER_TARGET="$TARGET_8B"
export VELA_CLUSTER_DEVICE=cuda:0
bash scripts/run_vela_v2_cluster_eval.sh --preflight --out "$OUT_DIR"
```

执行节点准备 `$OUT_DIR/plan.json`，以 `tables` 为顶层键。每表是有序 case 数组，每条填写 `id`、`tool` 和 `args`。`tool` 为下文所列入口的文件名去掉扩展名。`args` 逐元素填写原生 CLI 参数。路径中的 `{out}` 展开为运行目录，其它输入填写冻结资产的绝对路径。SGLang、vLLM 各用独立环境时，在 case 的 `python` 填对应解释器。

```json
{
  "tables": {
    "2": [
      {"id": "fit", "tool": "run_p0_borrowed_pair", "args": ["run-all", "--work", "{out}/pair8b", "--arms", "projected_topk", "borrowed_topk", "--evaluate"]},
      {"id": "quality", "tool": "run_p0_borrowed_pair", "args": ["summarize", "--work", "{out}/pair8b"], "stdout": "{out}/quality8b.json"}
    ]
  }
}
```

上例假定已运行 §5.3 的 P0 `prepare`，也可以把它放在 `fit` 前，声明 `artifact` 为 `{out}/pair8b/plan.json`。选择的表必须有实际 case。用 `artifact` 声明由原生入口写出的最终文件，用 `stdout` 接收只打印到 stdout 的报告。日志和完成回执写入 `$OUT_DIR/logs/tableN/`。相同 commit 和命令可用 `--resume` 跳过已验收 case。失败留下的输出先保留，确认原生恢复方式后用新输出路径重试。

```bash
bash scripts/run_vela_v2_cluster_eval.sh --table 2 --out "$OUT_DIR" --dry-run
bash scripts/run_vela_v2_cluster_eval.sh --table 2 --out "$OUT_DIR" --resume
bash scripts/run_vela_v2_cluster_eval.sh --table all --out "$OUT_DIR" --resume
```

`--table all` 适用四表 case 和预置资产均已配置的单执行环境。集群并行时按 §4.2 分 lane，每个调度任务用各自的 `--out`，共享冻结的资产绝对路径。节点 rank、并行组和待测长度由调度计划写进 case。入口负责调度与回执，论文表由执行者核对覆盖率后汇总。

### 5.2 训练数据交付

```bash
python scripts/prepare_g2_training_pool.py --g0-sources "$G0_SOURCES" \
  --heldout "$FROZEN_PANELS" --size 50000 --out "$G2_POOL"
python scripts/fetch_longvale_media.py --inventory "$LONGVALE_INVENTORY" \
  --index "$LONGVALE_INDEX" --limit 2000 --out "$LONGVALE_MEDIA"
```

G2 基本输入为原 10K 的 ChartQA、TextVQA、VQAv2 来源回执和三套固定留出面板。用 `regeneration-extension` 续接已核验的再生前缀。LongVALE 取前 2,000 项的前提是索引已按冻结顺序核验与 LongVideoBench val+test 去重。媒体脚本验证索引摘要和归档成员信息，输出候选视频的 SHA-256。所需下载在集群执行，`HF_ENDPOINT` 支持国内镜像。

### 5.3 Table 2 / 4 · 同起点和成本

```bash
python scripts/run_p0_borrowed_pair.py prepare --scaled \
  --config "$P0_CONFIG" --train "$REGENERATED_IMAGE_RUN" \
  --ocrbench "$OCRBENCH_RUN" --chartqa "$CHARTQA_RUN" --allava "$ALLAVA_RUN" \
  --panel-size 160 --layers 17 25 33 --visual-budget 128 \
  --seed 42 --pavb-mode cross_head --pavb-init draft --reference-kl-weight 0.3 \
  --epochs "$EPOCHS" --grad-accumulation-steps 8 --anchors 32 \
  --reference-prefill-cache "$REFERENCE_CACHE" --work "$OUT_DIR/pair8b"
```

上例要求每个面板至少 160 张互斥图像。P0 按每个面板相同的 `--panel-size` 取样。历史 112/256/112 回执保留各自面板规模。以缩放计划的 `projected_topk` 与 `borrowed_topk` 提取主表对照。预算曲线在 `prepare` 增加 `--gpu-hour-budget`、`--quality-target` 和 `--common-preparation-receipt`。`run-all` 会续跑已有的 `opd_last.pt`，检查训练和评估回执；报告标注未达到的预算节点。正式预算口径采用同步更新时间和预填充准备卡时。

用 `scripts/p0_time_to_quality.py --receipt "$RECEIPT" --artifact "$REGEN_ARTIFACT" --gpu-count "$N"` 包裹共享再生。下面是对应的 Table 4 case，`--` 后续接冻结的官方准备命令。

```json
{"id":"shared-regen","tool":"p0_time_to_quality","args":["--receipt","{out}/regen-allocation.json","--artifact","{out}/prepared/train/regen/target_data.jsonl","--gpu-count","1","--","python","scripts/prepare_p0_assets.py","stage-regeneration","--config","/data/eval/p0.yaml","--train","/data/eval/g2-source","--ocrbench","/data/eval/ocrbench","--chartqa","/data/eval/chartqa","--allava","/data/eval/allava","--out","{out}/prepared"],"artifact":"{out}/regen-allocation.json"}
```

对竞品使用 `scripts/run_p0_competitors.py` 的 `register-driver`、`run` 和 `summarize`。以 `--method specforge_mmflash` 对齐本次冻结的 SpecForge checkout、虚拟环境和准备预算。CP 短程 profile 可提供实际成本和显存，只有完成同监督协议且到达预定质量目标才填 CP 的 Time-to-Quality。

导出可服务权重的两个步骤：

```bash
python -m vlm_dflash export "$OUT_DIR/pair8b/borrowed_topk" \
  --checkpoint ckpt_final.pt --out-dir "$OUT_DIR/borrowed-hf"
python scripts/export_sglang_draft.py --export "$OUT_DIR/borrowed-hf" \
  --target "$TARGET_8B" --visual-layer-ids 17,25,33 --out "$OUT_DIR/borrowed-native"
```

### 5.4 Table 3 · 长视频分布式训练

用 `scripts/sample_video_frames.py` 解码采样帧，用 `scripts/capture_video_features.py` 的 `--frames`、`--media-metadata`、`--question`、`--config`、`--contract` 与 `--out` 生成对应的离线库。原生 Borrowed 库额外设置 `--borrowed-visual-layers 17 25 33` 和与 CP 整除的 `--borrowed-visual-shards`。先核验实际视觉 token 数和媒体摘要，再给每个长度填匹配的投影、原生 Borrowed 存储和模型契约。

Table 3 case 示例，可按长度、基线和拓扑复制。机内 CP=8，跨机 DP 由总 world size 决定。多节点 `distributed` 改用 `--nnodes`、`--node-rank`、`--rdzv-backend=c10d`、`--rdzv-endpoint` 和统一的 `--rdzv-id`，每个节点一份 case 配置，使用共享的训练输出路径。完成产物由 rank 0 写入。

```json
{"id":"n1-128k-borrowed","tool":"train_visual_sharded","distributed":["--standalone","--nproc-per-node=8"],"args":["--backend","nccl","--context-parallel-size","8","--draft-dtype","bfloat16","--visual-exchange","query","--fused-visual","--frozen-visual-kv","--native-borrowed-kv","--prefetch-native-kv","--grad-bucket-mib","64","--overlap-gradients","--features","/data/eval/128k-native","--contract","/data/eval/contract.json","--checkpoint","/data/eval/init.pt","--steps","16","--seed","419","--profile-phases","--cuda-trace-step","4","--no-save-weights","--out","{out}/raw/t3-128k-borrowed"],"artifact":"{out}/raw/t3-128k-borrowed/train_summary.json"}
```

KV-Exchange 对照用 `--visual-exchange kv`、投影特征库和相同 checkpoint，移除 `--fused-visual`、`--frozen-visual-kv`、`--native-borrowed-kv`、`--prefetch-native-kv`。单进程 SDPA/FlexAttention 核对可用 `scripts/benchmark_v2_training.py` 和冻结的 `--set drafter.attention_backend=sdpa` 或 `--set drafter.attention_backend=flex_attention`。若论文要求真实 SpecForge DP，单进程结果按其实际基线标注。

### 5.5 Table 1 · 原生服务与独立一致性

SGLang 图像三臂共用 `--target`、`--source`、`--images-dir`、`--limit`、`--requests`、`--concurrency`、`--ignore-eos`、`--new-tokens`、`--warmup` 和 `--repeats`。建议 `--concurrency 1 8 16 32 64 --requests 128 --limit 128 --new-tokens 128 --warmup 8 --repeats 3`。原生 AR 不给草稿。Projected 固定 `--arm projected --draft "$PROJECTED_NATIVE" --speculative-tokens 5`。在各臂 `--engine-options` 固定 Triton / PyTorch sampling / page size / CUDA Graph 参数，借用 Full 的内置 target prefill graph 需禁用。记录实际运行批大小，客户端并发是负载参数。

```bash
python scripts/benchmark_native_visual_sglang.py --target "$TARGET_8B" \
  --arm borrowed --draft "$BORROWED_NATIVE" --visual-target-layers 17,25,33 --speculative-tokens 5 \
  --source "$IMG_EVAL_JSONL" --images-dir "$IMG_EVAL_DIR" --limit 128 --requests 128 \
  --concurrency 1 8 16 32 64 --ignore-eos --new-tokens 128 --warmup 8 --repeats 3 \
  --target-graph --engine-options "$ENGINE_GRAPH" --max-num-seqs 64 \
  --visual-route page-summary:32:33:64:8:0.8:cooldown \
  --verify-roofline-ridge-rows "$RIDGE_ROWS" --verify-roofline-ar-fallback --verify-roofline-mixed-ema \
  --compact-target-graph-batches 1 2 4 8 12 16 24 32 40 48 56 64 \
  --output "$OUT_DIR/raw/t1-8b-full.json"
```

目标卡上先测 Roofline；A6000 的 64 行仅作为开发期观察。超过 ridge 的混合批只有可重放的紧凑形状才发草稿。页摘要覆盖长视频时沿用已冻结的 `--video-mme`、`--videos-dir`、`--video-frames` 或 `--video-frame-profile`、`--video-height`、`--video-width` 和 `--max-model-len`。容量测试记录首个实际失败档和回执。

vLLM AR 使用 `scripts/benchmark_native_visual_vllm.py`，逐档设置 `--batch` 和 `--limit`，固定 panel、像素、输出上限、重复数和图设置。该入口测批处理生成，保留其原有计时边界。需要跨引擎同口径 streaming TTFT/TPOT 时，先补齐对应 harness。

vLLM 的单档 case 例如：

```json
{"id":"8b-vllm-ar-b16","tool":"benchmark_native_visual_vllm","python":"/data/envs/vllm/bin/python","args":["--target","/data/models/Qwen3-VL-8B-Instruct","--source","/data/eval/images.jsonl","--images-dir","/data/eval/images","--limit","128","--batch","16","--new-tokens","128","--repeats","3","--warmup","8","--target-graph","--output","{out}/raw/t1-vllm-ar-b16.json"],"artifact":"{out}/raw/t1-vllm-ar-b16.json"}
```

确定性验证独立运行，使用已冻结的审计输入，并将 AR 和各草稿的 `collect` 回执交给 `compare`。示例：

```bash
python scripts/audit_native_verifier.py collect --mode sglang-deterministic \
  --input "$AUDIT_INPUT" --target "$TARGET_8B" --output "$OUT_DIR/strict-ar.json"
python scripts/audit_native_verifier.py collect --mode sglang-deterministic --arm borrowed \
  --input "$AUDIT_INPUT" --target "$TARGET_8B" --draft "$BORROWED_NATIVE" \
  --draft-format sglang --visual-target-layers 17,25,33 --output "$OUT_DIR/strict-borrowed.json"
python scripts/audit_native_verifier.py compare --input "$AUDIT_INPUT" \
  --ar "$BF16_AR_RECEIPT" --spec "borrowed=$BF16_BORROWED_RECEIPT" \
  --strict-ar "$OUT_DIR/strict-ar.json" --strict-spec "borrowed=$OUT_DIR/strict-borrowed.json" \
  --expect-rows "$AUDIT_ROWS" --require-strict --output "$OUT_DIR/parity.json"
```

BF16 输入必须是同一 `audit_native_verifier.py collect` 格式。AR 和草稿的生产吞吐 JSON 单独归档。

### 5.6 当前入口覆盖边界

SGLang 的借用 worker 当前校验原生 Qwen3-VL 模型类。35B-A3B 的现有 `scripts/run_qwen36_a100_benchmarks.sh` 可做七方法 vLLM 预检。35B Borrowed Serving、P0 的 DocVQA 和长视频混训/质量面板、Table 3 的真实 SpecForge DP 与 Table 4 的 CP 收敛项，需要各自的正式适配或测量回执。按 §6 保留这些表位，显式记为待验证。当前入口可以调度已就绪的 8B 图像、Video-MME Serving、长视觉 CP × DP 和按预算收敛任务。

## 6. 最终交付的 4 张论文主表与验收纪律

### 6.1 目标主表清单（依据正式回执汇总至 `$OUT_DIR/tables/table{1..4}.md`）
- **Table 1**：推理端到端主表
  - Panel A：`Qwen3-VL-8B` & `Qwen3.6-35B-A3B`（单卡 TP1），`BS = 1, 8, 16, 32, 64` 对比 `SGLang (Native AR)`、`vLLM (Native AR)`、`SGLang + DFlash (Static K=5)`、`VelaDraft V2 (Ours)`（含 Throughput、vs. AR、vs. Static DFlash、AL、P50 TTFT/TPOT、Drafter Visual KV、Deterministic Token-Exact AR）。
  - Panel B：`Qwen3-VL-8B` 长视频 `32K / 64K / 128K` 对比 `SGLang (Native AR)`、`SGLang + DFlash (Full / Uniform Stride)`、`VelaDraft V2 (Ours)`（含 Max Resident BS、AL、P50 TPOT、Throughput、vs. AR、Drafter Visual KV）。
- **Table 2**：满训收敛质量与无损性主表（仅 4 行：`Qwen3-VL-8B` + `Qwen3.6-35B-A3B`，`DFlash (SpecForge Ref)` vs `VelaDraft V2 (Ours)`，覆盖 `OCRBench / ChartQA / DocVQA / ALLaVA / LongVideoBench / Video-MME` 与 4,000 次聚类配对 bootstrap 95% CI）。
- **Table 3**：长视频分布式训练主表
  - Panel A：单机 8 卡 `32K / 64K / 128K / 256K` 对比 `SpecForge (PyTorch SDPA, Dense Mask)`、`SpecForge (PyTorch FlexAttention, DP)`、`DFlash + Standard Context Parallel (All-Gather KV)`、`VelaDraft V2 (Ours)`（表注写明原生 FA2/FA3 不支持 DFlash 非因果多锚点块掩码，`FlexAttention` 为单卡编译态 FlashAttention 级基线）。
  - Panel B：`1 / 2 / 3 Nodes (8 / 16 / 24 GPUs)` 机内 NVLink CP × 机间 IB DP 强/弱扩展效率与跨机通信占比。
- **Table 4**：端到端训练成本主表（3 行：`SpecForge (DFlash)`、`DFlash + Standard CP (All-Gather KV)`、`VelaDraft V2 (Ours)`，统计缓存磁盘、峰值显存、到目标 AL 墙钟时间与总 GPU-hours、终态 Macro AL 与私有视觉 KV）。

### 6.2 不可违背的实验红线
1. **严格口径一致**：所有对比在同一机器、同一驱动、同一输入顺序、同一 `max_new_tokens` 和计时边界（不含模型加载与预热，含草稿/验证/路由全部开销）下完成；每个档位至少 2–3 次技术重复。
2. **禁止静默替换与兜底伪造**：遇到 OOM、不支持算子或未跑完项，必须如实标为 `OOM` / `BLOCKED` / `PENDING` 并记录真实峰值显存与错误日志，绝不静默减长、降精度、删样本或拿开发集旧数补表。
3. **吞吐与确定性无损分栏**：生产 BF16 图吞吐与 `--enable-deterministic-inference` / FP32 严格逐 token 一致性分别记录、互不混称；所有 ΔAL 必须附按图像/视频 ID 聚类的 4,000 次配对 bootstrap 95% CI。
4. **单卡计时防干扰**：跑 Table 1 延迟/吞吐的 GPU 严禁与任何训练/重压缩/大文件拷贝共享同卡或抢满主机 CPU/磁盘。
5. **持续落盘与可选 HF 同步**：入口按 case 保存日志及成功回执。执行者每完成一个表或分片更新交付清单。如配置了 `<HF_RESULT_REPO>`（且已验证写权限），通过单发布器增量推送到 `eval/vela_v2_cluster_v1/runs/<run_id>/`，绝不覆盖仓库中已有权重或他人结果，绝不泄露 token 或私有 SSH 信息。
