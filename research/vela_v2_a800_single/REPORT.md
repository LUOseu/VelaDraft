# 单张 A800 上的 VelaDraft V2 验证

在一张 A800-80GB PCIe 上，16K Top-256 的 Routed VelaAttn 端到端算子时间为 **3.03 ms**，同掩码 FlexAttention 为 **11.93 ms**。完整的四臂 P0 开发闭环也已跑完，覆盖参考再生、共享准备、训练、16 个 checkpoint 和逐 token 留出评估。 [P0 曲线](p0-smoke.pdf) · [干预计划](../../INTERVENTION_PLAN.md)

## 算子、前缀与路由

| 对照 | 基线 | 候选 | 测量范围 |
|---|---:|---:|---|
| 4K Top-256 Flex → Routed VelaAttn atomic | 3.672 ms | 1.984 ms | 形状准备、前向、反向 |
| 16K Top-256 Flex → Routed VelaAttn atomic | 11.930 ms | 3.027 ms | 形状准备、前向、反向 |
| 16K Top-256 Routed atomic → Routed owner | 3.027 ms | 4.181 ms | 同掩码，后者的 K/V 反向行单写者 |
| 16K Exact 组内共享 → Ampere 自动调参 | 1.727 ms | 1.328 ms | 仅前向。前反向分别为 8.932 和 8.669 ms |
| 32K 前缀拼接 → 预留尾槽 | 0.269 ms | 0.034 ms | BF16 单层 K/V 追加，尾槽 128 行 |
| 64K 前缀拼接 → 预留尾槽 | 0.518 ms | 0.034 ms | 同上 |
| 32K 合成视觉分片 PyTorch → Triton | 682.07 ms | 21.05 ms | 单 rank 两层小模型 BF16，更新 2–5 的中位数 |
| 8K 页式借用单分片 → 8 splits、3 stages | 0.808 ms | 0.185 ms | CUDA Graph replay，B=2、Q=8 |

16K Exact 自动调参相对原 grouped forward 改善了前向。Exact 前反向仍慢于本轮 FlexAttention 的 **3.778 ms** 和 Speculators v0.8.1 的 **3.791 ms**。Routed owner 消除了该反向路径的 K/V 原子争用，当前形状的吞吐由 atomic 路径领先。Exact 前向的 wider tile 可以跨锚点复用视觉前缀，owner 的每锚点查询与噪声计算仍各自执行。 [算子原始记录](raw/validation/logs/)

视觉分片替换的是视觉段，文本和噪声保持独立可见性。单 rank 合成对照使用 head dimension 8，首步包含了编译，PyTorch 和 Triton 分别耗时 1.16 s 和 1.99 s。已用同一启动器在单 rank 通过 32K、64K、128K 的两步冒烟与滚动 checkpoint 写入。融合分片、预留尾槽和冻结借用 K/V 的最终 12 项 CPU/CUDA 测试均通过。 [单节点矩阵](raw/validation/matrix-one-rank/)

VelaServe 在请求边界复用已解析 slot。Split-KV 的输出通过同页 gather + Flash SDPA 对照，8K 对照的 Flash SDPA 本身是 0.372 ms。16K Top-256 的随机路由归约把分配峰值增量从 25.84 MiB 降到 6.56 MiB，选择耗时从 1.020 ms 增至 1.267 ms。4K 随机输入在近并列边界回退，保留和原路由相同的输出；融合归约保留为显式选项。 [页式及路由记录](raw/validation/logs/)

## P0 从准备到留出评估

单卡使用 Qwen3-VL-8B、24 条 ChartQA 与 8 条 TextVQA 再生参考。四臂从同一随机初始化起步，各训练 2 个 epoch，8 次优化器更新，每步累积 8 条参考，每条最多 32 个锚点。共享磁盘缓存包含 32 条记录、约 378 MiB，冻结教师提取与写入 4.10 s，完整准备进程计入每臂 22.83 GPU 秒。四臂各 64 次训练取样均命中缓存，每臂使用 10,406 个监督槽。

| 第 8 步 | Projected full | Projected Top-128 | Borrowed full | Borrowed Top-128 |
|---|---:|---:|---:|---:|
| 4 图留出 AL | 1.0000 | 1.0323 | 1.0000 | 1.0323 |
| 到 checkpoint 的累计 GPU 秒，含共享教师准备 | 52.25 | 48.69 | 48.74 | 48.82 |

每臂评估第 2、4、6、8 步 checkpoint，统一选取独立留出池中的 4 张图，每份 checkpoint 生成 128 个 token。16 份记录合计 **2,048 个 token** 与 AR 精确一致。开发曲线从已再生数据开始计时，目标再生与逐点评估单独保留日志。正式工具还可把有实测 receipt 的共同再生时间计入每臂。单种子短跑主要验证接口和预算计量，AL 仍接近 1，正式规模与多种子质量结论仍待实测。 [逐点读数](p0-smoke.json) · [汇总图](p0-smoke.pdf)

## 实测范围

- Nsight Compute 在该 A800 容器返回 `ERR_NVGPUCTRPERM`，现有统计使用 CUDA Event。2/8 rank 真实 NCCL、实拍长视频跨卡扩展和 35B 链路仍需相应硬件与资产。 [权限日志](raw/validation/logs/ncu-access.log.gz)
- 已接通竞品总账入口与两遍 Visual-KL 完整性检查，真实 SpecForge-MMFlash、Speculators 和 DFlash/EDR 的训练及固定原生引擎终评需要各自的版本锁定驱动。表中的 Speculators 读数使用上游算子，范围为相同输入的内核对照。 [Speculators 上游](https://github.com/vllm-project/speculators)
- 正式 P0 仍需至少 10K 有监督再生参考、完整留出和可持久保存教师缓存与优化器状态的卷。当前 A800 的目标模型和临时 checkpoint 位于 `/dev/shm`。 [Qwen3-VL-8B 上游](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)

最终本地回归 1,573 项通过、80 项跳过。A800 上注意力、页式借用、路由、分片与教师三个专项共 84 项通过。 [复现与日志](REPRODUCE.md)
