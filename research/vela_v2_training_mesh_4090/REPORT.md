# 视觉上下文组与数据并行训练

`train_visual_sharded.py` 支持 `--context-parallel-size`。每个上下文组处理一条参考序列，组内交换查询及注意力状态。多个组的局部目标共享全局监督权重分母，反向后在训练世界里累加一次参数梯度。四 rank Gloo 对照使用两条不同长度、不同监督权重的序列，核对了全局 loss、所有参数梯度和两次 AdamW 更新。 [实现](../../vlm_dflash/dflash/visual_sharded_training.py) · [稠密参考对照](../../tests/test_visual_sharded_training.py)

## 8 rank Gloo 长上下文

同一台 Linux 主机，8 个 CPU rank 分为两个四 rank 上下文组。每组每次更新处理一个不同的合成参考，8 个完整 anchor 块分给组内四个 rank。使用两层小型 DFlash、FP32、每 rank 一个计算线程和 1,024 行视觉分块。各档独立执行两次更新。表中同步墙钟为每步最慢 rank，取两个更新的中位数。 [原始结果复算](summary.json)

| 每条参考视觉行 | 每 rank 拥有 | 两组每步处理 | 每步墙钟中位数 |
|---:|---:|---:|---:|
| 33,792 | 8,448 | 67,584 | 0.213 s |
| 67,584 | 16,896 | 135,168 | 0.284 s |
| 135,168 | 33,792 | 270,336 | 0.530 s |

每步全局监督槽位 48，六步均产生有限 loss 和权重更新。该组验证上下文所有权、组间数据独立和分布式启动。 [128K 合成原始记录](raw/synthetic-135168.json.gz)

## 真实视频输入

单张约 48 GiB RTX 4090 原生 NCCL 启动读取 Video-MME 625 的 135,168 视觉行和真实 MRoPE，以发布 DFlash 权重执行一步 AdamW。4 个 anchor 块提供 28 个监督槽位。取数 8.58 s，训练步 2.78 s，整步 11.37 s，峰值 allocated 38.43 GiB。 [单卡原始记录](raw/video-nccl.json.gz)

两个 CPU Gloo rank 各作为一个上下文组，分别加载 Video-MME 625 和 SA-V `sav_000001` 的真实 33,792 行捕获。两个组在一次全局更新合计处理 67,584 个视觉行和 28 个监督槽位。使用同一发布权重，loss 为 3.25862，整步墙钟 29.91 s。原版常驻 AdamW 状态尝试在高内存占用时收到 SIGKILL。受限内存复跑对每个参数使用 PyTorch AdamW 的相同首步，并即时释放矩状态。首步等价在启动分布式前逐位核对。这个复跑覆盖真实双样本的数据分配和一次参数更新。 [双样本记录](raw/video-gloo.json.gz) · [原尝试](raw/video-gloo-original.log.gz) · [临时状态复跑](first_update.py)

## 运行时兼容性

在 PyTorch 2.8.0+cu128 复现了旧 Gloo 微基准的参考失败。同一版本把 `F.pad` 的最大 int64 哨兵转换为最小 int64，使被补齐的 K/V 行进入参考注意力。显式创建 int64 缓冲并复制有效位置后，该微基准在同环境通过。独立稠密公式确认原视觉分片输出的最大绝对误差低于 1.5e−7。 [旧版本失败](raw/baseline-benchmark-test.log.gz) · [独立参考](raw/independent-dense-test.log.gz) · [修复后测试](raw/runtime-tests.xml.gz)

最终本地全量回归 1,495 项通过、52 项跳过，Linux 运行时专题 8 项通过。真实 8 GPU 上的 NCCL 子组、链路字节和持续训练吞吐需要在相应硬件上测量。 [本地测试](raw/full-cpu.xml.gz) · [运行命令](REPRODUCE.md) · [完整性校验](SHA256SUMS)
