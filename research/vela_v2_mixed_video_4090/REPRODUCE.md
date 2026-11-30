# 复现混合长度真实视频训练

本实验使用 Qwen3-VL-8B 的发布 DFlash 权重、SA-V `sav_000001` 的 33,792 行捕获、Video-MME 625 的 67,584 行及 135,168 行捕获。FeatureStore 视图链接原分片，共用已验证的冻结头，保留原始 MRoPE、目标层和各自的序列长度。 [已有捕获准备](../vela_v2_long_capture_4090/REPRODUCE.md) · [多源捕获准备](../vela_v2_training_mesh_4090/REPRODUCE.md)

设置 `VELA_ASSET_ROOT`、`VELA_LONG_CAPTURES` 和空的 `WORK`。使用 PyTorch 2.8.0+cu128 和原生 NCCL。四步 CUDA 运行从 32K 视频开头，交替读取 32K 和 128K。两个 CPU Gloo 进程各拥有一个数据组，分别处理 32K 与 64K 捕获，每组走两步常驻 FP32 AdamW。Gloo 两臂复用同一 FeatureStore。探针在训练结束后打印 FeatureStore 方法调用和全局梯度归约时间。

```bash
mkdir -p "$WORK/base" "$WORK/optimized" "$WORK/out"
git archive 300933e vlm_dflash scripts tests pyproject.toml | tar -xf - -C "$WORK/base"
git archive 1162bcc vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_training_mesh_4090/link_video_features.py \
  research/vela_v2_mixed_video_4090/trace_mesh.py | tar -xf - -C "$WORK/optimized"
mkdir -p "$WORK/base/research/vela_v2_mixed_video_4090"
cp "$WORK/optimized/research/vela_v2_mixed_video_4090/trace_mesh.py" \
   "$WORK/base/research/vela_v2_mixed_video_4090/"
gzip -dc raw/run.sh.gz >"$WORK/run.sh"
bash "$WORK/run.sh" "$WORK"
```

从报告目录复算原始记录。

```bash
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --output /tmp/vela-mixed-video-summary.json
cmp summary.json /tmp/vela-mixed-video-summary.json
```
