# 复现 8×8 草稿层编译对照

使用 `dddacd70c0eafa381b0f8360b9ee3120fa55a777` 的训练代码和 Qwen3-VL-8B DFlash 发布权重。输入与早期短图实验相同，为 64 条 ChartQA/COCO 离线特征。每次更新处理 64 个样本，学习率固定为零。 [输入准备](../../vela_v2_4090/REPRODUCE.md)

在仓库根目录运行。用空目录复测，使 DFlash 层在第一次编译时没有同一进程或先前实验生成的编译产物。首个 eager 进程会写入底层 FlexAttention 的编译缓存。第二个 compiled 进程重用相同缓存目录。按 eager、首次编译、重用编译缓存、eager 的顺序启动四个独立进程。

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export RESULTS=/path/to/fresh-experiment-directory
mkdir -p "$RESULTS/code"
git archive dddacd70c0eafa381b0f8360b9ee3120fa55a777 scripts/benchmark_v2_training.py vlm_dflash pyproject.toml \
  | tar -xf - -C "$RESULTS/code"
flock "$VELA_ASSET_ROOT/gpu.lock" \
  bash research/vela_v2_review_followup_4090/compile64/run.sh "$RESULTS"
```

每个进程预热 4 次更新，再同步测量 12 次更新。整进程 wall 包括加载、预热、测量和最终文件摘要。表中窗外耗时是进程 wall 减去同步窗口时间。CUDA 优化器事件覆盖 FP32 master 梯度拷贝、梯度裁剪、AdamW 和草稿权重回写。日志通过 `TORCH_LOGS=recompiles` 记录 guard 重编译。汇总脚本核对各臂的源代码、checkpoint、特征身份、配置及逐步实际工作量。

```bash
cd research/vela_v2_review_followup_4090/compile64
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-compile64-summary.json
cmp summary.json /tmp/vela-compile64-summary.json
```
