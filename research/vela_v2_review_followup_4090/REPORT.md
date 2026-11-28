# 4090 训练执行复测

短图训练同时启用草稿层编译和延后读取更新指标，稳态吞吐从 **13,565 提升到 15,271 有效监督位置/s（+12.6%）**，峰值 allocated 从 **14.67 降到 13.84 GiB**。使用真实 67,584 视频 token 特征时，精确 VelaAttn 与 FlexAttention 的整步吞吐相差约 0.6%。 [原始记录复算](summary.json)

## 短图训练

ChartQA 和 COCO 离线特征使用发布版 Qwen3-VL-8B DFlash。基线和组合都采用微批 8、累积 2、fused AdamW、mmap、零 DataLoader worker、紧凑锚点、原地 CE 512 和 FlexAttention。按基线、组合、组合、基线启动四个进程。每个进程预热 4 步，再测 12 步、192 个样本和 71,726 个有效监督位置。 [第一轮基线](raw/stack/eager-a.json.gz) · [第一轮组合](raw/stack/stacked-a.json.gz)

| 执行方式 | 两次位置/s | 合计位置/s | CUDA 优化器阶段中位数 ms | 峰值 allocated GiB | 进程总时长 s |
|---|---:|---:|---:|---:|---:|
| Eager，立即读取指标 | 13,484 / 13,646 | 13,565 | 39.39 / 39.41 | 14.67 | 51.57 / 50.30 |
| 分层编译，延后读取指标 | 15,302 / 15,239 | 15,271 | 39.50 / 39.48 | 13.84 | 56.25 / 56.70 |

四个窗口的逐步 loss 相同。组合的 accuracy 最大绝对差为 0.00221，梯度范数最大绝对差为 0.00273。全进程时长还包括加载、预热、编译及结果摘要。本轮复用了主机已有的 Inductor 缓存。长期任务可以用这组组合做下一轮等时收敛对照，短实验先量化编译启动成本。 [逐步指标](raw/stack/stacked-a_updates.jsonl.gz) · [编译单开关对照](../vela_v2_scale_4090/REPORT.md#草稿器层编译) · [延迟读取单开关对照](../vela_v2_review_4090/REPORT.md)

固定 8×8、每次更新 64 个样本时，保持延后读取指标并单独开启层编译，稳态吞吐增加 8.2%，峰值 allocated 降低 0.84 GiB。首次编译与缓存复用的窗外成本分别增加 15.06 s 和 6.39 s。 [8×8 独立复测](compile64/REPORT.md)

## 真实长视频训练

使用 Video-MME `625` 的 512 帧捕获，包含 67,584 个视频 token 和 70,334 个总位置。沿用已归档的冻结头和离线特征，普通 trainer 处理完整序列。每一步对同一段视频取 16 个锚点块，共有 112 个监督位置。两臂都采用微批 1、累积 1、fused AdamW、mmap、原地 CE 512 和延后读取指标。VelaAttn 使用 GQA 打包、连续地址选项和 KV owner 反向。每个进程预热 2 步后测 6 步，按 Flex、Vela、Vela、Flex 排列。 [视频捕获报告](../vela_v2_long_capture_4090/REPORT.md) · [捕获摘要](raw/video/capture_summary.json.gz)

| 注意力 | 两次整步均值 ms | 合计位置/s | 峰值 allocated GiB |
|---|---:|---:|---:|
| FlexAttention | 809.89 / 838.39 | 135.90 | 19.669 |
| VelaAttn exact | 822.29 / 835.59 | 135.11 | 19.670 |

运行时报告确认了两个原生 CUDA 后端。各步 loss 相同，VelaAttn 的 accuracy 最大绝对差为 0.00893，梯度范数最大绝对差为 0.03882。两种整步吞吐落在各自重复窗口的波动范围内。该长视频试验覆盖一个真实样本和单卡普通 trainer。训练比较固定学习率为零，用于量执行差异。CPU 专题回归 64 项通过、25 项跳过。 [Flex 原始测量](raw/video/flex-a.json.gz) · [Vela 原始测量](raw/video/vela-a.json.gz) · [测试记录](raw/targeted-cpu.xml.gz)

[复现命令](REPRODUCE.md) · [完整性检查](SHA256SUMS)
