# DFlare 同源续训、教师打分与 checkpoint 实测

使用发布的第 75,000 步 DFlare 权重续训 Qwen3-VL-8B-Instruct。草稿器从目标第 1、17、33 层取特征，保留逐层融合和独立目标 K/V 投影。在报告 49,140 MiB 显存的 RTX 4090 上，五组训练的峰值 allocated 均约 27.62 GiB。ALLaVA 使用指令训练池的 16 图外部样本，OCRBench 使用 v1 测试集的 16 图分层样本。两组与本轮 64 条续训参考无解码图像重叠。 [发布权重](raw/published-source.json.gz) · [输入散列](raw/inputs.sha256.gz) · [运行环境](raw/runtime.json.gz)

## 名义等时的 Stage 2 对照

两臂从同一个离策略 Stage 1 权重启动独立优化器，同一训练种子的前 64 个参考样本、游标、学习率和锚点计数逐步吻合。在策略臂 64 步耗时 10.913 秒，重新采样 512 条分支，共 3,584 个分支槽位。离策略臂跑 77 步，在下一次完整更新结束时达 10.939 秒，超出名义预算 0.026 秒。时间涵盖更新内的图像准备、教师、草稿前反向与优化器。 [在策略训练](raw/stage2_on-updates.jsonl.gz) · [等时训练](raw/stage2_off_time-updates.jsonl.gz)

| 权重 | ALLaVA MAL | OCRBench MAL |
|---|---:|---:|
| 发布 DFlare | 3.048 | 3.688 |
| Stage 1 离策略 TV | 3.066 | 3.641 |
| Stage 2 等时离策略 TV | 3.103 | 3.463 |
| Stage 2 在策略 TV | 3.084 | 3.641 |

MAL 为实际生成 token 数除以验证轮数。相对等时离策略，在策略的 ALLaVA 差值为 −0.019，按图配对 bootstrap 95% 区间为 [−0.104, +0.063]。OCRBench 差值为 +0.178，区间为 [−0.056, +0.334]，在策略组与 Stage 1 的点估计相同。两组外部样本上的所有对照合计 128/128 条与严格串行目标逐 token 一致。OCRBench 在策略组和等时离策略组的验证轮数为 78 和 82，实计目标前向次数为 306 和 305。 [ALLaVA 逐槽](raw/allava-oracle.json.gz) · [OCRBench 逐槽](raw/ocrbench-oracle.json.gz)

## 层融合的实际精度

五组训练各有 9/9 个 FP32 master 融合参数变化，最大单元素变化为 5.47×10⁻⁴。两组 EDR 各有一个实际 BF16 logit 改变，三个 TV 臂的 BF16 logits 在首尾完全一致。五组用于前向的 BF16 融合概率在各自首尾都逐项相同。训练后的草稿 Q 投影和目标 K/V 投影都有数值变化。 [更新参数比对](raw/parameter-changes.json.gz) · [融合快照示例](raw/stage2_on-summary.json.gz) · [原论文的层融合结构](https://aclanthology.org/2026.emnlp-main.1503/)

## 视觉优先级及高视觉依赖槽位

在相同发布权重、种子和名义 12 秒预算下，普通 EDR 跑了 45 步，视觉优先 EDR 跑了 44 步。前 44 个参考样本及锚点计数逐步匹配。分别测得 12.147 和 12.121 秒。视觉代理使用单次带图前向中的视觉注意力质量和预测熵，参与训练的锚点抽样。 [普通 EDR](raw/edr-summary.json.gz) · [视觉优先 EDR](raw/edr_visual-summary.json.gz)

ChartQA/COCO 留出集沿用带图与去图的同目标、同答词全词表 KL。16 张图共 512 个答案 token，其中 129 个达到 Q4 下界 2.6995 nats。每组都核验了 prompt 摘要和目标答案 ID。Q4 统计每轮真正抵达的接受前缀和首个拒绝位置。 [原始 KL](../vela_v2_time_frontier_4090/raw/heldout-visual-dependence.json.gz) · [验证轮事件](raw/q4-eval-samples.jsonl.gz)

| 权重 | Q4 接受 / 抵达 | 整体 MAL |
|---|---:|---:|
| 发布 DFlare | 58 / 115 | 2.695 |
| Stage 1 离策略 TV | 57 / 116 | 2.560 |
| Stage 2 等时离策略 TV | 58 / 114 | 2.626 |
| Stage 2 在策略 TV | 59 / 114 | 2.626 |
| 普通 EDR | 56 / 114 | 2.639 |
| 视觉优先 EDR | 56 / 114 | 2.653 |

Stage 2 的 Q4 变化为 +0.88 个百分点，按图配对 95% 区间为 [−1.94, +4.20]。视觉优先相对普通 EDR 的 Q4 变化为 0.00 个百分点，区间为 [−2.61, +2.73]。每个对照内，两臂抵达的是完全相同的 114 个 Q4 位置。六组共 96/96 条与严格串行目标逐 token 一致。 [Q4 汇总与配对区间](summary.json)

## 共享图文前缀

两次复测在八张训练图上使用完全相同的草稿路径。每图 4 个锚点、每锚点 4 条 7-token 分支，视觉长度为 66–192 token。每图一轮预热、三轮实际计时，共 24 个配对窗口。计时覆盖冻结目标的视觉和文本计算至预测层隐状态，草稿抽样、反向和优化器另外处理。 [首次计时](raw/teacher-shared.json.gz) · [重复计时](raw/teacher-shared-repeat.json.gz)

| 教师执行方式 | 首次总耗时 | 重复总耗时 | 每次视觉前向数 | BF16 argmax 一致 |
|---|---:|---:|---:|---:|
| 每条分支独立图文预填充 | 16.897 s | 16.886 s | 384 | 896 / 896 |
| 共享预填充，串行打分 | 10.238 s | 10.143 s | 24 | 888 / 896 |
| 共享预填充，树打分 | 1.712 s | 1.709 s | 24 | 881 / 896 |

树打分把 768 个后缀位置合并为 481 个节点。相对缓存串行提速 5.93–5.98×，相对独立图文预填充提速 9.87–9.88×。两次树打分都出现 15 个与独立预填充不同的 BF16 argmax。参考 logits 中 12 个并列，另 3 个首二分数差为 0.125。 [逐窗口和数值结果](raw/teacher-shared-repeat.json.gz) · [DFlash2 共享教师对照](../vela_v2_dflash2_4090/REPORT.md) · [DSpark 重复对照](../vela_v2_dspark_4090/REPORT.md)

## 采样和导出

Stage 2 在策略权重在 16 张 OCRBench 图、三个种子和 32-token 上限下，T=0、T=1 均为 48/48 对逐 ID 一致。严格串行校验使用同一目标 RNG、贪婪草稿提议和 checkpoint 记录的 FlexAttention 草稿后端。按 OCRBench v1 答案评分，两条路径在 T=0 各得 42/48，在 T=1 各得 40/48。T=1 有 9 张图在种子之间得到不同的目标输出，此协议的目标前向次数为纯目标 864 次、带草稿 927 次。 [采样与参考答案](raw/ocrbench-sampling.json.gz)

HF 导出重新加载后，42 个张量共 604,013,321 个值与 Stage 2 checkpoint 逐项相等，独立目标 K/V 和层融合配置一并保存。导出原件位于远端临时内存盘。 [导出验真](raw/export-verification.json.gz)

## 完整恢复与仅权重输出

用真实 DFlare 以种子 44 启动 12 步计划。完整模式在第 4 步保存，退出重启后继续到第 8 步。仅权重模式从相同发布 checkpoint 连续执行第 1 至 8 步。两组的完整训练计划摘要相同，8 条更新记录中的样本、损失、梯度范数、游标、学习率均一致，最终 42 个权重张量逐项相同。 [第 4 步核验](raw/checkpoint-pause-proof.json.gz) · [第 8 步对照](raw/checkpoint-comparison.json.gz)

| 保存事件 | 文件大小 | 序列化与原子替换 |
|---|---:|---:|
| 完整恢复态，第 4 步 | 7.88 GiB | 9.51 s |
| 完整恢复态，第 8 步 | 7.88 GiB | 9.16 s |
| 完整模式的第 8 步评估权重 | 1.13 GiB | 1.06 s |
| 仅权重模式的第 8 步评估权重 | 1.13 GiB | 0.86 s |

计时在服务器的 `/tmp` 文件系统上实测，自待写对象准备完成起算。固定预算的仅权重模式省去每次约 7.88 GiB 的恢复文件，保留评估和下一阶段 warm-start 所需权重。完整模式保存原优化器、调度器和数据游标。 [完整态写入事件](raw/io-resume.jsonl.gz) · [仅权重写入事件](raw/io-weights-only.jsonl.gz) · [复现命令](REPRODUCE.md)

项目回归测试 1,393 项通过、44 项跳过，4090 专题测试 110 项通过、1 项跳过。DFlash2 和 DSpark 的既有归档报表按当前代码重新计算，输出字节一致。 [CPU 测试](raw/cpu-qa.xml.gz) · [4090 测试](raw/cuda-qa.xml.gz) · [归档校验](SHA256SUMS)
