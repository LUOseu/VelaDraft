# 复现 SGLang 页上视觉打分

使用提交 `13a2263` 的服务代码、SGLang 0.5.23、Qwen3-VL-8B-Instruct 与 DFlash 第 75,000 步权重。目标验证开启原生 CUDA Graph，预填充和草稿执行 eager。两臂均在目标第 33 层读取最后提交的查询，选位预算为可用视觉输入的 1/32。 [模型、数据及环境](../vela_v2_sglang_target_route_graph_4090/REPRODUCE.md)

```bash
mkdir -p "$RESULTS"
for family in images video; do
  gzip -dc "research/vela_v2_sglang_paged_route_4090/raw/options-$family.json.gz" > "$RESULTS/options-$family.json"
done
for mode in triton torch; do
  python research/vela_v2_sglang_paged_route_4090/measure_route.py --backend "$mode" \
    --target "$TARGET" --draft "$SGLANG_DRAFT" --video "$VIDEOS/625.mp4" \
    --engine-options "$RESULTS/options-video.json" --output "$RESULTS/long-$mode.json"
done

for run in torch-a triton-a triton-b torch-b; do
  python scripts/benchmark_native_visual_sglang.py --arm borrowed \
    --target "$TARGET" --draft "$SGLANG_DRAFT" --source "$SOURCE" --images-dir "$IMAGES" \
    --engine-options "$RESULTS/options-images.json" --output "$RESULTS/images-$run.json" \
    --visual-route attention:32:33 --visual-route-backend "${run%-*}" --target-graph --limit 16 \
    --requests 32 --concurrency 1 8 16 32 --warmup 8 --repeats 2 --max-model-len 2048 \
    --max-num-seqs 32 --gpu-memory-utilization 0.65 --new-tokens 24 \
    --min-pixels 65536 --max-pixels 1048576 --timeout 120
done
```

视频计时使用真实目标页，两个相同输入请求并发。CUDA event 覆盖同一批请求的逻辑行装配、页解析、打分和选位。第一轮与后续选位时间分开统计。图像负载使用四个独立进程，每进程第一轮作为预热后的额外稳定窗口，第二轮用于报告吞吐。以实际完成的 token 数除以累积客户端用时。 [主机执行脚本](raw/run.sh.gz)

同输入审计使用 `audit.py` 调用两种实现，输入为当前请求批、已提交查询、页表和原生缓存。该进程单独开启，额外读取和同步只发生在审计中。 [审计命令与参数](raw/run-audit.sh.gz)

`mixed_shape.py --output "$RESULTS/mixed-shape.json"` 使用合成原生页表，验证 64 行混合批的分组分配。统计五次热态调用，额外显存从启动调用前的 CUDA allocator 基线计起。 [分组内存测量命令](raw/run-mixed.sh.gz)

```bash
cd research/vela_v2_sglang_paged_route_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-paged-route-summary.json
cmp summary.json /tmp/vela-paged-route-summary.json
```
