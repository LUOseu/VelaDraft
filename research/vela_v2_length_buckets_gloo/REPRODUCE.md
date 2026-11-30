# 复现混合视频长度分组

使用 Qwen3-VL-8B 合约及 DFlash 第 75,000 步发布权重。输入为 SA-V `sav_000001` 和 Video-MME `625` 分别以 16,896 和 33,792 个视觉 token 捕获的四份 FeatureStore。用相同的冻结头文件，并保留参考回答和原始三轴 MRoPE。`sav-16k`、`625-16k`、`sav-32k`、`625-32k` 是本轮的源捕获目录名。 [视频捕获和输入准备](../vela_v2_video_4090/REPRODUCE.md) · [归档来源](raw/manifest.json.gz)

在 Linux 用 PyTorch 2.8.0+cu128 的 CPU Gloo 路径。每个 rank 用 6 个 PyTorch 计算线程。四次独立运行只在中间两次加 `--length-bucket-steps 2`。每次完成两步 BF16 草稿、FP32 AdamW。启动脚本链接原始分片并复制索引与 manifest。

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export VELA_VIDEO_CAPTURES=/path/to/four-capture-directories
export WORK=/path/to/fresh-experiment-directory
mkdir -p "$WORK/code"
git archive 4a44a6c7fac3687a017d0a8a92201cc8c799401f vlm_dflash scripts pyproject.toml \
  research/vela_v2_training_mesh_4090/link_video_features.py \
  research/vela_v2_mixed_video_4090/trace_mesh.py \
  research/vela_v2_length_buckets_gloo | tar -xf - -C "$WORK/code"
flock "$VELA_ASSET_ROOT/gpu.lock" \
  bash "$WORK/code/research/vela_v2_length_buckets_gloo/run.sh" "$WORK"
```

默认 Python 为 `$VELA_ASSET_ROOT/venv/bin/python`。可用 `VELA_PYTHON` 指向另一份版本相同的环境。就绪时间来自同一主机单调时钟，训练进程退出后探针记录每 rank 的绝对锚点位置与随机种子。汇总脚本核对捕获、权重、梯度归约载荷和每步实际监督。

在仓库根目录核对运行源码，再检查归档与复算。

```bash
gzip -dc research/vela_v2_length_buckets_gloo/raw/source-sha256.txt.gz | shasum -a 256 -c
cd research/vela_v2_length_buckets_gloo
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-length-buckets-summary.json
cmp summary.json /tmp/vela-length-buckets-summary.json
```
