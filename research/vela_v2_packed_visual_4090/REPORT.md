# 128K 视觉训练的特征缓冲

离线 loader 把当前 rank 持有的视觉行和本组共享的文本行放进同一个设备缓冲，顺序与解码器的视觉和文本分区一致。模型直接使用它，保留原始 token 行和 MRoPE。更新及记录完成后，launcher 释放设备缓冲，下一步再读入特征。手工构造的分段张量继续通过同一个训练 API。 [loader](../../scripts/train_visual_sharded.py) · [训练 API](../../vlm_dflash/dflash/visual_sharded_training.py)

两个 Gloo rank 的稠密参考对照覆盖独立特征张量和打包张量，比较 loss、全部参数梯度、AdamW 更新和归属于本 rank 的视觉特征梯度。Linux 套件还执行了两 rank 的精确续训对照。 [数值验证](../../tests/test_visual_sharded_training.py) · [Linux 专题](raw/test.xml.gz)

## 真实 128K 视频

同一张约 48 GiB RTX 4090 上，使用 Video-MME 625 的实际 135,168 视觉行、5,429 行文本和同一发布 DFlash 权重。相同 dtype 的两臂保持四个锚点、28 个监督槽位、FP32 AdamW 状态和同样的梯度归约配置。每个进程四步，峰值覆盖所有步，时间采用去掉首步后的中位数。 [复现](REPRODUCE.md)

| 配置 | 峰值 allocated | 取数中位数 | 训练步中位数 | 整步中位数 |
|---|---:|---:|---:|---:|
| BF16 基线 | 30.99 GiB | 2.155 s | 1.389 s | 3.544 s |
| BF16 仅提前释放 | 30.99 GiB | 2.150 s | 1.359 s | 3.566 s |
| BF16 打包并提前释放 | 27.77 GiB | 2.168 s | 1.371 s | 3.564 s |
| FP32 基线 | 43.11 GiB | 5.194 s | 2.240 s | 7.416 s |
| FP32 打包并提前释放 | 36.68 GiB | 5.174 s | 2.113 s | 7.295 s |

完整优化使 BF16 峰值少 **3.22 GiB（10.4%）**，FP32 峰值少 **6.44 GiB（14.9%）**。上下文每行包含三个 4,096 维的目标激活，实际峰值的变化与省去的特征拼接缓冲大小一致。同一 dtype 的逐步 loss 在所有运行中相同。BF16 整步中位数从 3.544 到 3.564 s。FP32 为一组配对窗口。 [配对复算](summary.json) · [BF16 原始窗口](raw/bf16-packed-a.json.gz) · [FP32 原始窗口](raw/fp32-packed.json.gz)

## 取数时的活跃缓冲

附加探针在独立进程运行 BF16 基线与只提前释放配置。在第二步开始 materialize 特征时，活跃显存由 13.82 降至 10.60 GiB。取数阶段峰值由 **17.05 降到 13.82 GiB**。只提前释放配置的整步峰值仍为 30.99 GiB，发生在后续训练阶段。探针的结果单独报告。 [基线探针](raw/probe-base.log.gz) · [释放探针](raw/probe-release.log.gz)

本地全量回归 1,499 项通过、52 项跳过。Linux 专题 10 项通过。显存读数覆盖单卡上同一份真实 128K 视频，真实多 GPU 的持续训练仍需对应硬件验证。 [本地回归](raw/full-cpu.xml.gz) · [完整性校验](SHA256SUMS)
