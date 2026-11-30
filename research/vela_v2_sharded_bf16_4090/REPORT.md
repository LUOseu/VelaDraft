# 视觉分片训练的 BF16 计算与 FP32 更新

`--draft-dtype bfloat16` 让草稿前反向、视觉特征和冻结词表头使用 BF16。视觉注意力只在当前块内升到 FP32，保留 FP32 softmax 统计。BF16 梯度转到 FP32 master 后再归约，词表 CE、AdamW 矩和暖启动权重也使用 FP32。普通 trainer 与视觉分片路径共用梯度提升和权重回写函数。 [实现](../../vlm_dflash/dflash/visual_sharded_training.py) · [按块精度提升](../../vlm_dflash/dflash/visual_sharded_attention.py)

两 rank Gloo 回归从同一 BF16 计算梯度分别执行内置分桶和独立 FP32 求和，检查两次 AdamW master 更新和权重回写逐位一致。小型离线捕获另验证了保存及重载。两步 warm-start 中有 82,367 个保存值无法由 BF16 精确表示。 [多 rank 参考](../../tests/test_visual_sharded_training.py) · [重载原始记录](raw/warm-start.log.gz)

## 单卡 128K 真实视频

在同一约 48 GiB RTX 4090 上使用 Video-MME 625 的 135,168 个视觉行、同一发布 DFlash 权重、同样的四个锚点和 28 个监督槽位。FP32、BF16、BF16、FP32 分别在独立进程执行四步。每臂计时统计各进程去掉首步后的 6 个更新，显存峰值包含首步。端到端更新包含 mmap 特征读取、设备复制、前反向和优化器。 [参数与原始记录复算](summary.json)

| 计算 dtype | 输入阶段中位数 | 训练步中位数 | 整步中位数 | 峰值 allocated | 峰值 reserved |
|---|---:|---:|---:|---:|---:|
| FP32 | 5.047 s | 2.273 s | 7.317 s | 43.11 GiB | 45.54 GiB |
| BF16 | 2.109 s | 1.380 s | 3.536 s | 30.99 GiB | 35.86 GiB |

BF16 峰值 allocated 少 **12.12 GiB（28.1%）**，训练步约 **1.65×**，整步约 **2.07×**。两臂每 rank 每步都提交 2,516,716,544 字节的 FP32 梯度和 26 次参数归约。相同 dtype 的两个进程逐步 loss 一致。FP32 四步 loss 为 5.176、3.397、3.788、4.292，BF16 为 5.185、4.137、4.297、4.241。该对照衡量执行效率与有限更新，涵盖一个真实样本。 [FP32 原始窗口](raw/fp32-a.json.gz) · [BF16 原始窗口](raw/bf16-a.json.gz)

## 双视频常驻优化器状态

两个 CPU Gloo rank 各读取一段 33,792 行真实视频，即 Video-MME 625 和 SA-V `sav_000001`。同一全局更新合计处理 67,584 个视觉行和 28 个监督槽位。使用常驻 FP32 AdamW 状态完成 **两步**，整步墙钟为 12.80 和 12.27 s，loss 为 3.266 和 3.801。两步的参数归约均提交全量 FP32 梯度。 [双视频记录](raw/bf16-dual-gloo.json.gz)

最终本地全量回归 1,496 项通过、52 项跳过，Linux 专题 41 项通过。真实 8 GPU 上的持续吞吐、链路流量和长程数值仍需实测。 [本地回归](raw/full-cpu.xml.gz) · [Linux 回归](raw/test.xml.gz) · [复现](REPRODUCE.md) · [完整性校验](SHA256SUMS)
