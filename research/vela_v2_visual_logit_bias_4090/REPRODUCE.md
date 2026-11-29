# 复现借用视觉注意力偏置试验

使用 Qwen3-VL-8B Instruct、发布版 DFlash、ChartQA/COCO 再生训练集和 16 张留出图。偏置是每个草稿层一个标量，作用于缩放后的视觉 attention logits。保持同一套借用层和最多前 128 个视觉位置。 [数据准备](../vela_v2_4090/REPRODUCE.md) · [上一轮层映射协议](../vela_v2_visual_layer_mapping_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export RESULTS=/path/to/fresh-experiment-directory
campaign=research/vela_v2_visual_logit_bias_4090
mkdir -p "$RESULTS/code"
git archive bc5c73ed888951dde2cfdb687e30fb06a4ecb6a9 \
  vlm_dflash scripts pyproject.toml tests/test_shared_visual_kv.py "$campaign/run.sh" \
  | tar -xf - -C "$RESULTS/code"
bash "$RESULTS/code/$campaign/run.sh" "$RESULTS"
cp "$campaign/benchmark_kernel.py" "$RESULTS/code/$campaign/benchmark_kernel.py"
(cd "$RESULTS/code" && PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 \
  flock "$VELA_ASSET_ROOT/gpu.lock" "$VELA_ASSET_ROOT/venv/bin/python" \
  "$campaign/benchmark_kernel.py" --output "$RESULTS/raw/kernel.json")
```

运行脚本会先验证 CUDA 算子，再用两个各 12 张图且互斥的再生训练子集筛选与复选。零偏置始终进入复选，其余候选为 `±1、±2、±4` 逐层或同时施加到三个草稿层。按连续前缀匹配总数排序，再比较第三槽，两项都平时优先零偏置。独立留出评估比较同预算投影、零偏置借用和复选排名最高的非零偏置借用。所有臂使用相同目标提示和逐 token 贪婪验证。合成测速在同一输入上交替测量偏置 0 与 −4 的 CUDA Graph 重放，每个 graph 包含 64 次 kernel 启动。

```bash
archive="$PWD/$campaign/raw"
(cd "$RESULTS/code" && gzip -dc "$archive/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-visual-logit-bias-summary.json
cmp summary.json /tmp/vela-visual-logit-bias-summary.json
```
