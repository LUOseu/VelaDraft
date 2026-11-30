# 复现借用视觉 KV 的多锚点打包训练

使用 Qwen3-VL-8B、发布版 DFlash、ChartQA/COCO 的 64 条再生训练回答与 16 张留出图。借用层为 1、17、33，每个锚点保留前 128 个视觉位置。四臂均使用 BF16、FP32 master、fused AdamW 和树式教师打分。每次更新处理同一条参考，最多四个锚点，每锚点两条七槽分支。 [数据与权重准备](../vela_v2_4090/REPRODUCE.md) · [留出协议](../vela_v2_borrowed_budget_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export RESULTS=/path/to/fresh-experiment-directory
export SCRATCH=/path/to/fresh-checkpoint-scratch
campaign=research/vela_v2_packed_borrowed_train_4090
mkdir -p "$RESULTS/code" "$SCRATCH"
git archive 8886abac972803746a611b758cead4d81968aa89 vlm_dflash scripts pyproject.toml "$campaign/run.sh" \
  | tar -xf - -C "$RESULTS/code"
bash "$RESULTS/code/$campaign/run.sh" "$RESULTS" "$SCRATCH"
```

脚本以串行、打包、打包、串行的顺序运行，每臂从相同父权重训练 48 步。稳态比较使用第 9–48 步的同步更新时间，整个训练进程墙钟另计。每种执行方式的第一臂用完成后的 checkpoint 做同视觉预算的独立留出续写。脚本归档实际权重摘要后清理其临时权重，需要至少约 2.4 GiB checkpoint 空间。

```bash
archive="$PWD/$campaign/raw"
(cd "$RESULTS/code" && gzip -dc "$archive/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-packed-borrowed-train-summary.json
cmp summary.json /tmp/vela-packed-borrowed-train-summary.json
```
