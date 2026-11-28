# 复现实时视觉路由的目标图接线

使用提交 `7d8f3cd` 的服务代码、SGLang 0.5.23、Qwen3-VL-8B-Instruct 和 DFlash 第 75,000 步权重。在同一张 49,140 MiB RTX 4090 上对照 eager、仅目标验证图、目标验证图与草稿提案图同时开启。全部使用第 33 层的实时路由，草稿视觉预算为原生视觉 token 的 1/32。目标预填充使用 eager。 [模型、解码器与视频准备](../vela_v2_sglang_visual_route_4090/REPRODUCE.md)

```bash
mkdir -p "$RESULTS"
gzip -dc research/vela_v2_sglang_target_route_graph_4090/raw/options.json.gz > "$RESULTS/options.json"
export SGLANG_LOG_DECODE_GRAPH_KEY=1
for mode in dual target eager; do
  python research/vela_v2_sglang_target_route_graph_4090/describe.py --mode "$mode" \
    --target "$TARGET" --draft "$SGLANG_DRAFT" --video "$VIDEOS/625.mp4" \
    --engine-options "$RESULTS/options.json" --output "$RESULTS/$mode.json"
done
```

图像补齐对照只捕获物理批 4，客户端最多并发 3。抓取目标图的物理形状、裁切后的有效行数、选位次数和完成状态。 [原始运行脚本](raw/run.sh.gz)

```bash
gzip -dc research/vela_v2_sglang_target_route_graph_4090/raw/padded-options.json.gz > "$RESULTS/padded-options.json"
python scripts/benchmark_native_visual_sglang.py --arm borrowed --target "$TARGET" --draft "$SGLANG_DRAFT" \
  --source "$SOURCE" --images-dir "$IMAGES" \
  --engine-options "$RESULTS/padded-options.json" --output "$RESULTS/padded.json" \
  --visual-route attention:32:33 --target-graph --limit 4 --requests 6 --concurrency 3 --warmup 0 --repeats 1 \
  --max-model-len 2048 --max-num-seqs 4 --gpu-memory-utilization 0.65 --new-tokens 24 \
  --min-pixels 65536 --max-pixels 1048576 --timeout 120

cd research/vela_v2_sglang_target_route_graph_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-target-route-graph-summary.json
cmp summary.json /tmp/vela-target-route-graph-summary.json
```
