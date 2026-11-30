# DSpark 同源续训与共享教师实测

以发布的 DSpark 第 75,000 步权重续训 Qwen3-VL-8B-Instruct。该权重每轮提议八个 token，使用 rank-256 vanilla Markov 头和置信度头。训练在报告 49,140 MiB 显存的 RTX 4090 上运行，峰值约 29.54 GiB。ALLaVA 和 OCRBench 各 16 个外部样本与当前 64 条续训参考的图像无重叠。发布权重训练时是否见过这些评估图像未得到验证。 [权重来源](raw/published-source.json.gz) · [运行环境](raw/runtime.json.gz) · [原始数据复算](summary.json)

## 同父权重续训

Stage 1 在参考前驱上做离策略 TV。其后两组从同一父权重启动独立优化器，共享一个训练种子，前 64 次的样本、数据游标、学习率与锚点数逐步匹配。Stage 2 在策略用时 12.215 秒，由真实 Markov 链采样 512 条路径，为 4,096 个分支槽位获取教师分布。等时离策略用了 83 步，在完整更新边界停于 12.320 秒，超出名义预算 0.105 秒。计时覆盖同步更新期间的图像准备、教师打分、前反向和优化器。 [逐步记录](raw/stage2_on-updates.jsonl.gz) · [等时停止记录](raw/stage2_off_time-summary.json.gz)

| 权重 | 更新数 | 同步更新耗时 | ALLaVA MAL | OCRBench MAL |
|---|---:|---:|---:|---:|
| 发布 DSpark | — | — | 3.459 | 4.000 |
| Stage 1 离策略 TV | 64 | 9.807 s | 3.436 | 3.787 |
| Stage 2 等时离策略 TV | 83 | 12.320 s | 3.368 | 3.787 |
| Stage 2 在策略 TV | 64 | 12.215 s | 3.436 | 3.595 |

MAL 为实际生成 token 数除以验证轮数。相对等时离策略，在策略的 ALLaVA 差值为 +0.068，按图配对 bootstrap 95% 区间为 [−0.045, +0.206]。OCRBench 差值为 −0.192，区间为 [−0.488, +0.073]。两个面板的结果合计 128/128 条与严格串行目标逐 token 一致。 [ALLaVA Oracle](raw/allava-oracle.json.gz) · [OCRBench Oracle](raw/ocrbench-oracle.json.gz)

在策略权重的 self-draft 前缀中，Markov 修正后的平均 `1−TV` 在两组面板为 0.575 和 0.709，同前缀的 unary 分数为 0.354 和 0.485。相对等时离策略，置信度对 Markov 重叠的平均绝对误差从 0.188 增至 0.195、从 0.160 增至 0.172。对实际抵达的贪婪槽位，Brier 分数分别为 0.1335→0.1345 和 0.0988→0.0971。各权重的前缀与抵达集合随提议变化。 [逐槽与置信度记录](summary.json) · [公开 SpecOPD 的 DSpark 条件损失](https://arxiv.org/html/2611.02846v1#A4.SS1)

## 高视觉依赖槽位

ChartQA/COCO 留出集共 16 张图、512 个目标 token。沿用相同目标对同一答案位置带图与无图的全词表 KL，Q4 下界为 2.6995 nats，含阈值位置共 129 token。各组的目标 token ID 与 prompt SHA 逐条吻合。抵达槽位包括每轮已接受前缀和首个拒绝。 [Q4 事件和目标 ID](raw/q4-eval-samples.jsonl.gz) · [原始双遍 KL](../vela_v2_time_frontier_4090/raw/heldout-visual-dependence.json.gz)

| 权重 | Q4 接受 / 抵达 | 整体 MAL |
|---|---:|---:|
| 发布 DSpark | 57 / 114 | 2.994 |
| Stage 1 离策略 TV | 59 / 114 | 3.084 |
| Stage 2 等时离策略 TV | 51 / 115 | 2.909 |
| Stage 2 在策略 TV | 54 / 115 | 2.876 |
| 视觉 EDR，8 步 | 57 / 114 | 3.030 |

Stage 2 两组抵达同一批 115 个 Q4 坐标。差值为 **+2.61 个百分点**，按图配对 bootstrap 95% 区间为 [−0.96, +6.25] 个百分点。整体 MAL 同时下降 0.033。视觉 EDR 从发布权重起跑，8 步耗时 3.170 秒，骨干和两头均有权重更新，Q4 读数与初始相同。 [匹配位置与全部八槽](summary.json) · [更新参数核对](raw/parameter-changes.json.gz)

## 共享视觉前缀与树打分

两次复测用了完全相同的八条训练参考和草稿路径。每图四锚点、每锚点四条八 token 路径，共 24 个配对计时窗口。每个窗口分别测量独立图文预填充、共享图文预填充后串行打分、共享预填充后树打分。计时至目标模型预测层隐状态，词表投影作为独立数值检查。 [首次计时](raw/teacher-shared.json.gz) · [重复计时](raw/teacher-shared-repeat.json.gz)

| 教师执行方式 | 首次总耗时 | 重复总耗时 | 每次视觉前向数 | BF16 argmax 一致 |
|---|---:|---:|---:|---:|
| 每条路径独立图文预填充 | 16.620 s | 16.846 s | 384 | 1,024 / 1,024 |
| 共享预填充，串行打分 | 10.026 s | 10.186 s | 24 | 1,010 / 1,024 |
| 共享预填充，树打分 | 1.713 s | 1.720 s | 24 | 1,018 / 1,024 |

共享图文预填充将每次视觉前向从 384 次降到 24 次。树打分将 896 个后缀位置合并为 625 个节点，并把教师阶段耗时再缩短 **5.85–5.92×**，相对独立预填充合计 **9.70–9.79×**。两次复测都有 6 处树打分 argmax 差异，参考 logits 的前两名间距在 0 到 0.25 之间。这个数值边界与严格 HF 串行生成的等价读数分别记录。 [教师汇总](summary.json) · [上一轮 DFlash2 对照](../vela_v2_dflash2_4090/REPORT.md)

## 采样、导出与回归

Stage 2 在策略权重在 16 个 OCRBench 样本、三个种子和 32-token 上限下，T=0、T=1 均为 48/48 对逐 token 一致。对照用同一目标 RNG 并保持草稿贪婪提议。OCRBench v1 原始得分分别为两条路径各 42/48、40/48。T=1 的严格串行诊断，平均每请求同步用时从 0.429 秒增至 0.490 秒。 [配对生成和参考答案评分](raw/ocrbench-sampling.json.gz)

HF 导出重新加载后，40 个张量共 706,974,721 个值与原 checkpoint 逐项相等。权重及导出原件保留在远端临时内存盘。项目测试 1,390 项通过、44 项跳过，4090 专题测试 130 项通过、1 项跳过。另用两个微型 CPU 模型各跑通两次 Qwen3.5 dense/MoE 索引回放更新，验证 RNN Markov 状态与置信度权重能更新。 [导出验真](raw/export-verification.json.gz) · [CPU 测试](raw/cpu-qa.xml.gz) · [4090 测试](raw/cuda-qa.xml.gz) · [混合架构烟测](raw/gdn-indexed-cpu-smoke.log.gz) · [复现命令](REPRODUCE.md)
