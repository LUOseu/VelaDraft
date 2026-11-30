# 复现等视觉预算的借用 KV 对照

使用 Qwen3-VL-8B-Instruct、DFlash 第 75,000 步发布权重和原短图试验的 ChartQA/COCO 数据。准备 64 条再生训练回答及 16 张独立留出图。脚本同时检查准备好的训练集及实际再生训练输入与评估之间的图像字节交集。每个训练臂使用一个独立进程和约 2.4 GiB 临时 checkpoint 空间。 [输入准备](../vela_v2_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export RESULTS=/path/to/fresh-experiment-directory
export SCRATCH=/path/to/fresh-checkpoint-scratch
export CONTROL=/path/to/fresh-control-directory
campaign=research/vela_v2_borrowed_budget_4090
mkdir -p "$RESULTS/code" "$SCRATCH" "$CONTROL/code"
git archive e2af6b21afded510e8a22423d95691ef09ba500c vlm_dflash scripts pyproject.toml "$campaign/run.sh" \
  | tar -xf - -C "$RESULTS/code"
git archive db6f816814690f65a735448a3cafb64261453188 vlm_dflash scripts pyproject.toml "$campaign/run_control.sh" \
  | tar -xf - -C "$CONTROL/code"
bash "$RESULTS/code/$campaign/run.sh" "$RESULTS" "$SCRATCH"
bash "$CONTROL/code/$campaign/run_control.sh" "$CONTROL"
```

主脚本每次训练用 24 秒累计同步更新时间，达到预算后的第一个完整更新为终点。256 是学习率调度的共同步数参数。计时包含训练取数、教师前向、草稿器、反向和 AdamW，进程整体墙钟另记。每臂完成留出评估后清理其临时权重，并保留评估实际读到的权重摘要。SDPA 对照在独立进程物化同一份目标视觉 K/V，保留相同草稿文本缓存和目标验证。两次实验均使用相同的留出图、贪婪解码和每图 32 token 的上限。

```bash
archive="$PWD/$campaign/raw"
(cd "$RESULTS/code" && gzip -dc "$archive/campaign-source-sha256.txt.gz" | shasum -a 256 -c)
(cd "$CONTROL/code" && gzip -dc "$archive/control-source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-borrowed-budget-summary.json
cmp summary.json /tmp/vela-borrowed-budget-summary.json
```
