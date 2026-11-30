# 视觉分片训练的优化器状态恢复

`--save-state-every N` 在已完成的优化器边界写入滚动状态。rank 0 保存 FP32 权重和 AdamW 状态，每个 rank 保存样本游标、已消费样本身份、Torch CPU RNG 和当前 CUDA 设备 RNG。先同步临时文件，再替换 `train_state.pt`，写入失败由 rank 0 通知其他进程。`--resume-state` 校验特征和初始权重指纹、分组、精度、随机种子和训练配置。`--steps` 表示本次要达到的总更新数。 [实现](../../vlm_dflash/dflash/visual_sharded_state.py) · [复现](REPRODUCE.md)

## 单卡 CUDA 写入中断

同一张 RTX 4090，使用 FP32 master 的 BF16 模型、33,792 行合成视觉输入和单 rank NCCL。连续基线跑六步，每两步提交一次状态。独立进程在第 4 步保存期间实际退出，留下临时文件。正式状态仍是第 2 步。恢复后重新执行第 3、4、5、6 步。最终快照的 102 个张量内容与连续基线逐字节一致，游标和 loss 历史完全相同。 [中断日志](raw/interrupted.log.gz) · [复算](raw/recovery.json.gz)

这个小型试验的状态文件为 285,235 字节。恢复过程的第 4、6 步保存墙钟分别为 10.4 和 27.3 ms，单独记录在训练计时之外。发布 DFlash 的 629,179,136 个可训练参数以 FP32 权重和两组矩保存时，仅这些张量约需 7.03 GiB。滚动写入要同时容纳已提交状态和待提交文件。当前主机完成了小模型 CUDA 故障注入。 [保存验证器](verify_recovery.py) · [发布权重形状](../vela_v2_gradient_buckets_4090/REPORT.md)

## 两 rank 捕获数据

Gloo 测试使用真实 FeatureStore 格式的小型离线 fixture。两个数据组在前两步分别处理样本 `0, 2` 和 `1, 3`。恢复后第二轮继续处理同一顺序。连续与分段运行的 FP32 权重、AdamW 状态、loss 历史和各 rank 元数据逐项精确一致。另有已到目标步时的幂等重载、配置不同时的拒绝和写入失败保留旧文件的验证。 [回归用例](../../tests/test_visual_sharded_resume.py)

附加测试让两个 rank 在同一个上下文组内跳过样本 `1`。第 2 步提交时，数据游标已经到 3。续训使用该游标选择样本，最终序列为 `0, 2, 3, 0`，第 4 步游标为 5。整个最终状态与连续运行逐项精确一致。 [跳样复测](raw/skip-cases.xml.gz)

本地全量回归 1,499 项通过、52 项跳过。Linux 的运行时套件 9 项通过，包含跳样的补充套件 3 项通过。发布权重的真多 GPU 持久化开销和恢复行为需要足够的存储与对应硬件。 [本地回归](raw/full-cpu.xml.gz) · [Linux 回归](raw/test.xml.gz) · [完整性校验](SHA256SUMS)
