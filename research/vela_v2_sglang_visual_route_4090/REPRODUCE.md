# 复现 SGLang 原生长视频选位

使用提交 `3a25b56` 的路由代码、原生 SGLang 0.5.23 和 Qwen3-VL-8B-Instruct，加载同一份第 75,000 步 DFlash 草稿和借用映射 `1,17,33`。使用官方原片 `625`、`355`，每个视频采样 256 帧，保留 37,632 个原生视频 token。每臂在独立进程中向同一原片发出两次描述请求，两请求并发且各生成 32 token。使用 eager 目标和 eager 草稿。 [环境与原始视频](../vela_v2_native_video_4090/REPRODUCE.md)

```bash
mkdir -p "$RESULTS"
gzip -dc research/vela_v2_sglang_visual_route_4090/raw/options.json.gz > "$RESULTS/options.json"
for trial in 625-attention 625-stride 625-full 355-full 355-stride 355-attention; do
  python research/vela_v2_sglang_visual_route_4090/describe.py --route "${trial#*-}" \
    --target "$TARGET" --draft "$SGLANG_DRAFT" --video "$VIDEOS/${trial%-*}.mp4" \
    --engine-options "$RESULTS/options.json" --output "$RESULTS/$trial.json"
done

python research/vela_v2_sglang_visual_route_4090/measure_route_cost.py --route attention \
  --target "$TARGET" --draft "$SGLANG_DRAFT" --video "$VIDEOS/625.mp4" \
  --engine-options "$RESULTS/options.json" --output "$RESULTS/profile.json"
```

计时组各取一个窗口，原始日志保留启动和推理轨迹。选择成本使用独立进程的 CUDA event，测量单请求的原生页索引解析、临时 K 分块读取、GQA 打分和 Top‑K 选择。 [原始主机命令](raw/run.sh.gz) · [选位计时命令](raw/run-profile.sh.gz)

```bash
cd research/vela_v2_sglang_visual_route_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-sglang-route-summary.json
cmp summary.json /tmp/vela-sglang-route-summary.json
```
