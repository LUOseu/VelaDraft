# 复现上下文和数据并行训练

准备已归档的 Qwen3-VL-8B 合约和 DFlash 第 75,000 步权重。真实长视频使用 Video-MME 625 的 135,168 视觉行捕获。两组真实输入由 Video-MME 625 与 SA-V `sav_000001` 的 33,792 行捕获组成，两份 FeatureStore 共用同一个冻结头。脚本通过链接组合分片和索引。 [长视频捕获](../vela_v2_long_capture_4090/REPRODUCE.md) · [两源视频准备](../vela_v2_video_4090/REPRODUCE.md)

设置 `VELA_ASSET_ROOT` 和 `VELA_LONG_CAPTURE` 为当地资产路径。先准备用于 8 rank 合成、单卡真实捕获和双 CPU rank 捕获的目录。源版本 `d15eabd` 运行主组，`ce2a45b` 运行 Gloo 基线修复和受限内存复跑。脚本使用同一台 Linux 主机和 PyTorch 2.8.0+cu128。

```bash
mkdir -p "$WORK/code" "$WORK/out" "$RETRY/code" "$RETRY/out"
git archive d15eabd vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_training_mesh_4090/link_video_features.py | tar -xf - -C "$WORK/code"
git archive ce2a45b vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_training_mesh_4090/first_update.py | tar -xf - -C "$RETRY/code"
gzip -dc raw/run-mesh.sh.gz >"$WORK/run.sh"
gzip -dc raw/run-retry.sh.gz >"$RETRY/run.sh"
bash "$WORK/run.sh" "$WORK"
bash "$RETRY/run.sh" "$RETRY" "$WORK"
```

主运行的最后一组尝试用完整 AdamW 状态更新两段真实捕获。原主机在高内存占用时收到 SIGKILL，之前三组 8 rank 和单卡 NCCL 证据保留。受限内存复跑对每个参数使用 PyTorch AdamW 的同一首步公式，立即释放新创建的矩状态。脚本在启动分布式前做逐位一致的首步检查。 [原尝试](raw/video-gloo-original.log.gz) · [复跑入口](first_update.py)

```bash
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --output /tmp/vela-training-mesh-summary.json
cmp summary.json /tmp/vela-training-mesh-summary.json
```
