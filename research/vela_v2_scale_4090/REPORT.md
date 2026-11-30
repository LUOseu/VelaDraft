# VelaDraft V2 整步优化与扩大实验准备

整步吞吐的明确收益来自梯度累积、评分分块和数据路径。固定有效批量 16、每臂每窗 47,828 个监督位置，mmap、fused AdamW 和 CE 512 的窗口达到 **13,325 位置/s**，原执行组合两次合计为 **10,085 位置/s**，在此短图实验中相差 32.1%。图文单遍探针在长答案面板上的额外耗时从 **26.55% 到 5.66%**。[源代码、硬件与版本](raw/campaign_provenance.json.gz) · [复算汇总](summary.json)

## 微批、优化器和数据

RTX 4090、Qwen3-VL-8B 第 75,000 步发布 DFlash，训练特征来自 64 张图和目标生成答案。每个耗时窗口固定权重，AdamW 的学习率为零。读数包含数据读取、组批、H2D、前反向、梯度裁剪和更新。按有效监督位置计吞吐。改变微批的物理边界会改变 padding 与部分尾部锚点，因此同时报告样本和有效位置的吞吐。

| 微批 × 累积 | 位置/s | 样本/s | 峰值 allocated GiB |
|---|---:|---:|---:|
| 2 × 1 | 4,959 | 13.49 | 15.26 |
| 2 × 8 | 8,037 | 21.69 | 15.25 |
| 4 × 4 | 9,018 | 24.02 | 15.28 |
| 8 × 2 | 9,401 | 24.88 | 15.32 |
| 16 × 1 | 8,754 | 23.09 | 16.44 |
| 8 × 8 | 11,192 | 29.96 | 15.33 |
| 16 × 8 | 11,500 | 30.67 | 17.51 |

中间四组的有效批量为 16。后两组单独扩大有效批量到 64 和 128，优化器更新次数随样本预算变化。[微批 8、累积 2](raw/matched8x2.json.gz) · [较大批量](raw/production16x8.json.gz)

优化器和数据对照固定微批 8、累积 2，使用 4 CPU 线程，4 步预热、8 步计时。两次重复分别覆盖基础配置和双 worker 的组合。表中的 phase 用 CUDA 事件计完整 FP32 master 更新，包括拷贝梯度、裁剪、AdamW 和回写。

| 组合 | 位置/s | 峰值 GiB | 更新阶段中位数 ms | 评分 head 次数 |
|---|---:|---:|---:|---:|
| 基础，CE 128 | 10,386 / 9,801 | 15.33 | 65.22 | 384 |
| 仅 fused AdamW | 10,521 | 14.67 | 39.41 | 384 |
| 仅 foreach 拷贝 | 10,234 | 15.33 | 65.50 | 384 |
| Fused + foreach 拷贝 | 10,711 | 14.67 | 39.70 | 384 |
| Fused + CE 512 | 11,502 | 14.67 | 39.41 | 101 |
| Fused + CE 1024 | 11,467 | 14.82 | 39.41 | 53 |
| Fused + CE 512 + 双 worker + pinned H2D | 11,908 / 11,846 | 14.67 | 39.42 | 101 |
| Fused + CE 512 + mmap，零 worker | 13,325 | 14.67 | 39.41 | 101 |

Fused 模式把该阶段时间缩短约 39.6%，foreach 拷贝相对 fused 单独开启的变化在单窗波动范围内。开启 mmap 后，取数据的主线程中位等待从 167.14 降到 57.72 ms。双 worker 和 pinned H2D 组合将该等待降为 0.49 ms，其两次整步合计吞吐为 11,877。mmap 组合为一个窗口，规模化复测应保留重复。合并了重复的锚点计数读取，动态形状仍有计数同步。层编译和 GQA autotune 没有本轮整步证据。[Fused 窗口](raw/opt_fused.json.gz) · [mmap 逐步日志](raw/opt_mmap_ce512_updates.jsonl.gz) · [双 worker 重复](raw/opt_worker2_ce512_repeat.json.gz)

### 训练循环复测

两组对照都固定微批 8、累积 2、fused AdamW、mmap、原地分块 CE 512 和 4 个 CPU 线程。每臂有两个新的 12 步窗口，每窗 192 个样本、71,726 个有效位置。同步组按正序和反序测试，每个组独立核对权重、特征、代码摘要和监督工作量。 [复算汇总](summary.json)

| 对照组 | 组合 | 合计位置/s | 主线程取数据中位等待 ms |
|---|---|---:|---:|
| 微批同步 | 基线 | 13,392 | 58.17 |
| 微批同步 | CPU 锚点计数 | 13,359 | 57.69 |
| 微批同步 | 更新前集中检查 loss | 13,382 | 56.85 |
| 微批同步 | 两项同时开启 | 13,410 | 57.38 |
| mmap 数据路径 | mmap，零 worker | 13,403 | 57.88 |
| mmap 数据路径 | mmap，双 worker，pinned H2D | 12,178 | 0.45 |

同步组的吞吐变化都在 0.3% 以内，峰值 allocated 均约 14.67 GiB。收集逐步 loss 和 grad norm 时仍会读取设备，评分区仍有依赖监督 mask 的动态索引。两项同步开关保持按需启用。双 worker 将取数据等待压到 0.45 ms，整步吞吐下降 9.1%。在此特征存储与短图面板上选用 mmap 和零 worker。CPU 和 CUDA 回归覆盖随机序列、尾批、权重、工作量和非有限 loss 拒绝更新。 [同步基线](raw/sync_base.json.gz) · [两项同时开启](raw/sync_both.json.gz) · [配对 I/O 基线](raw/sync_mmap_base_final.json.gz) · [组合复测](raw/sync_mmap_workers_repeat.json.gz) · [CUDA 回归](raw/sync_final_cuda.xml.gz)

### 草稿器层编译

使用相同的微批 8、累积 2 组合，固定 BF16 草稿权重，预热 4 步并计时 12 步。直接按层做 `compile(dynamic=True)` 会对注意力调用计数特化，触发 Dynamo 的 8 次重编译限制。用 `torch.compiler.disable` 让计数在图外执行，两个反序窗口均完成编译和持续更新。 [重编译日志](raw/layers_compile.log.gz) · [复算汇总](summary.json)

| 草稿层执行 | 合计位置/s | 峰值 allocated GiB | 全进程用时 s |
|---|---:|---:|---:|
| 基线 | 13,353 | 14.673 | 46.39 / 46.88 |
| 直接编译 | 13,331 | 14.677 | 98.48 |
| 编译，计数留在图外 | 14,486 | 13.845 | 60.60 / 52.34 |

计数留在图外的方案将合计整步吞吐提高 8.5%，峰值降低约 0.83 GiB。全进程用时包含模型与 checkpoint 加载、预热、编译、计时与最终状态收集。逐步记录的 loss 相同，最后一个微批的 accuracy 最大差为 0.00221，grad norm 最大差为 0.00273。正式入口 `train.compile_draft_layers=true` 单独完成 14,421 位置/s 的窗口，保留了注意力调用计数。该开关计入精确恢复计划。计时用 `lr=0`，收敛和接受长度由相同预算的训练续跑评价。 [首轮](raw/layers_compile_stats_eager.json.gz) · [重复](raw/layers_compile_stats_eager_repeat.json.gz) · [训练入口](raw/layers_training_flag.json.gz)

## 单遍视觉探针与 GQA 核

四臂都用同一组 32 张 COCO、ChartQA 长答案图，共 1,825 个监督 token。每图一对预热、三对交替计时，关闭和开启各执行一次图文 target forward。无图 KL 对照在计时外。

| 注意力查询分块 | 词表熵分块 | 探针额外耗时 | 代理与 KL 的 Spearman ρ |
|---:|---:|---:|---:|
| 8 | 8 | 26.55% | 0.5924 |
| 8 | 256 | 10.65% | 0.5924 |
| 64 | 8 | 22.05% | 0.5924 |
| 64 | 256 | 5.66% | 0.5924 |

8/8 到 64/256 的视觉质量最大绝对差为 2.98×10⁻⁸，熵为 2.38×10⁻⁷，1,825 个 Top‑K 索引序列逐一相同。该面板上，仅质量和仅熵的相关性分别为 0.3575 和 0.5637。探针分块改善执行代价，代理排序的统计表现与上一配方一致。归档压缩版保留每个 token 的值和 Top‑K 序列摘要，完整数组仍在运行输出。[逐图配对计时和 token](raw/q64-e256.json.gz)

全层逐头诊断按图像划分校准和留出，各 16 张。校准集选出的第 29 层第 11 个查询头乘熵在留出集的 Spearman 为 0.6685，固定两层乘熵为 0.6500，仅熵为 0.6240。后续训练与路由对照仍以 64/256 的两层配方为起点。 [逐头诊断和图像级区间](../vela_v2_validation_4090/REPORT.md#逐头视觉探针)

同一 Triton tile 配置下，按共享 KV 头打包 Q。合成 16K 视觉位置的 exact 前向从 2.170 到 2.004 ms，固定 Top‑256 的前向从 0.316 到 0.271 ms。原子反向的 16K exact 前反向分别为 18.90 和 18.54 ms，KV owner 反向组合为 5.47 ms。同一短图训练窗口的 KV owner 组合用 scalar/grouped 前向为 13,697/13,669 位置/s。算子窗口记录核时间，未测得物理 DRAM 读字节。[16K exact](raw/grouped_v16384.json.gz) · [16K 路由](raw/grouped_routed_v16384.json.gz) · [训练入口](raw/main-attention-grouped.json.gz)

### 长视觉前缀与连续地址

在同一个 BF16 合成负载上扫描五种视觉长度。每行额外包含 256 个文本位置、48 个锚点、块长 8、32 个 Q 头、8 个 KV 头和 128 头维。每臂预热 4 次、计时 12 次。以下是前反向中位数，掩码准备和峰值另列于原始记录。Exact 使用同一有效窗口，Top‑256 两臂使用相同的固定视觉子集。 [完整扫描](summary.json)

| 视觉位置 | Speculators v0.8.1 exact ms | VelaAttn KV owner exact ms | Flex Top‑256 ms | VelaAttn grouped Top‑256 ms |
|---:|---:|---:|---:|---:|
| 512 | 0.699 | 0.946 | 0.955 | 2.205 |
| 1,024 | 1.029 | 1.051 | 1.136 | 2.175 |
| 4,096 | 1.888 | 1.529 | 2.608 | 2.182 |
| 8,192 | 3.211 | 2.634 | 4.848 | 2.094 |
| 16,384 | 6.092 | 5.538 | 9.766 | 2.400 |

`drafter.vela_contiguous_context=true` 在 exact tile 的上下文可用至多两个物理连续区间表示时省去逐行索引，复杂布局继续用索引。16K 的 grouped 前向从 2.007 降到 1.793 ms，含掩码准备的前反向从 18.921 到 18.893 ms。两文档多图布局的前向从 1.561 到 1.298 ms，含准备的前反向从 16.125 到 15.110 ms。实际收益随视觉长度、锚点和布局变化。74 项 CUDA 测试覆盖误差、图捕获和运行时布局变更。16K exact 的对照输出最大绝对误差为 0.000244。该设备没有 Nsight Compute 读数，计数栏标为未测。 [16K exact](raw/context_attention_exact-16384.json.gz) · [16K Top‑256](raw/context_attention_routed-16384.json.gz) · [多图布局](raw/context_attention_packed-ragged.json.gz) · [CUDA 测试](raw/context_attention_cuda.xml.gz)

## 混合目标、两阶段训练和视觉分片

Qwen3.5-0.8B 在 4090 跑通 indexed on-policy TV、off-policy TV、EDR、视觉优先级 EDR。每项是两次更新，用已发布目标和随机初始化的 1 层草稿。GDN 使用 Transformers 的 PyTorch 回退实现。额外用同一个 launcher 跑了视觉 EDR → indexed TV，Stage 2 的初始 SHA 与 Stage 1 的输出完全相同。重复带 `--resume` 的命令验证了完成阶段复用。[分阶段计划](raw/hybrid_stage_plan.json.gz) · [交接 SHA](raw/hybrid_stage_results.json.gz)

两 CPU Gloo rank 在合成 32K 视觉上下文各拥有 16,384 行，并分别处理 1 和 2 个完整块，完成两次实际 AdamW 更新。更短的两 rank 对照核对了每层隐状态、视觉梯度、权重梯度和权重更新，包含空 rank。单设备 NCCL launcher 在真实 8B 捕获数据上完成两次 FP32 更新。多卡通信和真实长视频属于后续资源验证。[CPU 32K 启动记录](raw/synthetic_32k_gloo_train_summary.json.gz) · [CUDA 捕获数据训练](raw/offline_visual_shard_train_summary.json.gz)

## 借用视觉 KV 与动态验证

真实 Qwen3-VL-8B 单锚点对照用 16 张留出图，同预算投影与借用两臂都保留最多前 128 个可见图像位置。固定参考前缀上的匹配 token 总数为 38（全量投影）、34（同预算投影）、28（同预算借用）。以下独立贪婪 rollout 每图生成 32 token，采用串行 parity 验证。rollout 的投影保留全量视觉位置，借用保留最多前 128 行。三组均为 16/16 逐 token 一致，借用路径验证了草稿本地 cache 只存文本。 [固定锚点](raw/representation_validation.json.gz) · [发布权重 rollout](raw/borrowed_rollout.json.gz) · [借用适配 rollout](raw/borrowed_adapted64_rollout.json.gz)

| 权重与运行方式 | 验证轮数 | 贪婪 AL | 单图墙钟中位数 |
|---|---:|---:|---:|
| 发布权重，全量投影 KV | 193 | 2.653 | 0.805 s |
| 发布权重，借用 KV | 208 | 2.462 | 0.823 s |
| 同表示 on-policy 适配 64 步，借用 KV | 216 | 2.370 | 0.830 s |

适配用相同层配对和早期视觉位置选择，64 次更新计时 14.31 s。该单种子短跑中适配后的验证轮数增加。借用路径用显式参数选择，标准投影仍是默认评估路径。[适配训练](raw/borrowed-adapt64_train_summary.json.gz)

前缀预算的 batched 选择用整数堆替换 DP。在同一合成条件概率与成本曲线上，B64、宽度 16 的 CPU 单次规划从 34.95 降到 1.15 ms，选择宽度和期望收益逐案例相同。GPU 验证耗时使用独立硬件 profile。设备与 batch 或上下文桶缺少实测时独立报错。实际 H20/H200 profile、轻载树调度和原生 worker 注册仍待跑通。两个原生页绑定已用实际 Triton 核和 CUDA Graph 重放固定形状的代表布局，真实引擎的 preemption、页容量和尾延迟仍要在对应运行时检查。[规划器 CPU 记录](raw/allocator_cpu.json.gz) · [原生 KV 绑定手册](../../docs/serving-bridge.md)

本地全量测试 1,247 项通过、32 项跳过，4090 环境专题测试 185 项通过。审查中修正了 ragged 本地 KV 掩码和分片 checkpoint 的标签继承。实际用借用适配权重做分片更新，产物记录本轮离线 CE、特征摘要及父权重的借用设置。 [本地测试](raw/extended_cpu.xml.gz) · [CUDA 测试](raw/final_cuda.xml.gz) · [实测权重元数据](raw/offline_sharded_checkpoint_metadata.json.gz)

[复现命令](REPRODUCE.md) · [扩大实验手册](../../docs/vela-v2-scale.md) · [SHA256 归档清单](SHA256SUMS)
