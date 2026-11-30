# 复现按需教师层和借用视觉 KV 的原生视频续训

使用 Qwen3-VL-8B-Instruct、DFlash 第 75,000 步发布权重及 Video-MME `625` 的 256 帧原生捕获，包含 33,792 个视觉 token。留出面板为原片互斥的 `sav_000001`、`163`、`355`，每段使用 16,896 个视觉 token。训练和评估都使用冻结目标层 1、17、33 与 1,024 行原生视觉预算。 [模型和训练捕获](../vela_v2_native_opd_4090/REPRODUCE.md) · [留出面板准备](../vela_v2_native_opd_holdout_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export VELA_VIDEO_INPUTS=/path/to/decoded-256-frame-inputs
export VELA_VIDEO_CAPTURES=/path/to/native-32k-capture-summaries
export VELA_CHECKPOINT_SCRATCH=/path/to/writable-scratch
export HELDOUT=/path/to/prepared-native-video-panel/eval.jsonl
export RESULTS=/path/to/fresh-experiment-directory
campaign=research/vela_v2_video_borrowed_train_4090
mkdir -p "$RESULTS/code"
git archive a4d19a92310e1d084b3b75136e847ba3e2c5d2b3 vlm_dflash scripts pyproject.toml \
  "$campaign/profile_train.py" "$campaign/run.sh" | tar -xf - -C "$RESULTS/code"
bash "$RESULTS/code/$campaign/run.sh" "$RESULTS" "$HELDOUT"
```

脚本以串行、打包、打包、串行的顺序各执行三步，从同一父权重启动。每个进程的第 2、3 步进入稳态读数。CUDA 事件只围绕草稿状态构建与前向，在训练进程完成后读取。同步整步包含视频输入、教师预填充、分支打分、梯度和优化器。每种模式的第一次运行用同一 checkpoint 执行三段留出续写，然后清理该次的临时权重。单臂至少需要约 2.4 GiB checkpoint 空间。

```bash
archive="$PWD/$campaign/raw"
(cd "$RESULTS/code" && gzip -dc "$archive/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-video-borrowed-train-summary.json
cmp summary.json /tmp/vela-video-borrowed-train-summary.json
```
