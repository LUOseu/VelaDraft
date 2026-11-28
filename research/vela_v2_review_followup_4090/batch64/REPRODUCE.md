# 复现固定 64 样本更新

用 `ec224f4` 的训练代码及 Qwen3-VL-8B DFlash 第 75,000 步发布权重。离线输入沿用 64 条 ChartQA/COCO 特征和原配置。每组独立启动 Python，依次执行 8×8、16×4、16×4、8×8。每次预热 2 次更新，测量 8 次。基准固定学习率为 0。 [输入准备](../../vela_v2_4090/REPRODUCE.md)

原始启动脚本从 `VELA_ASSET_ROOT` 读入 `pilot_v2`、`assets` 和 `venv`。在当前目录运行以下命令，复测使用新的 `RESULTS`。 [原始启动脚本](raw/run.sh.gz)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export RESULTS=/path/to/fresh-experiment-directory
mkdir -p "$RESULTS/code"
git archive ec224f4 scripts/benchmark_v2_training.py vlm_dflash pyproject.toml \
  | tar -xf - -C "$RESULTS/code"
gzip -dc raw/run.sh.gz >/tmp/vela-batch64.sh
flock "$VELA_ASSET_ROOT/gpu.lock" bash /tmp/vela-batch64.sh "$RESULTS"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-batch64-summary.json
cmp summary.json /tmp/vela-batch64-summary.json
```

整步吞吐用实际样本数或有效监督位置数除以同步窗口墙钟时间。优化器 CUDA 事件覆盖 FP32 master 梯度拷贝、梯度裁剪、AdamW 和草稿权重回写。峰值区分 allocated 和 reserved。两个微批都读取相同特征，每次更新处理相同数量的样本。物理分组可改变 padding、有效位置数、锚点抽样和微批内 loss 归一化。
