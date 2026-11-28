# 复现 SGLang 借用草稿 CUDA Graph

使用单张 49,140 MiB RTX 4090、SGLang 0.5.23、Qwen3-VL-8B-Instruct 和 DFlash 第 75,000 步权重。测量使用 `0f0546b` 的运行代码及同一工具链、封装权重和 16 图验证集。开启图的进程与 eager 进程共享同一目标和草稿权重，命令按 eager、graph、graph、eager 启动四次。 [初始模型和环境](../vela_v2_sglang_4090/REPRODUCE.md)

```bash
mkdir -p "$RESULTS"
gzip -dc research/vela_v2_sglang_proposal_graph_4090/raw/engine-image.json.gz > "$RESULTS/engine-image.json"

for arm in eager-a graph-a graph-b eager-b; do
  graph=()
  if [[ "$arm" == graph-* ]]; then
    graph=(--proposal-graph-batches 1 2 4 8 16 --proposal-graph-text 256 --proposal-graph-visual 1024)
  fi
  python scripts/benchmark_native_visual_sglang.py --arm borrowed --target "$TARGET" --draft "$SGLANG_DRAFT" \
    --source "$SOURCE" --images-dir "$IMAGES" --engine-options "$RESULTS/engine-image.json" \
    --output "$RESULTS/$arm.json" --target-graph "${graph[@]}" \
    --limit 16 --requests 32 --concurrency 1 8 16 --repeats 3 --warmup 8 \
    --max-model-len 2048 --max-num-seqs 16 --gpu-memory-utilization 0.65 --new-tokens 24 \
    --min-pixels 65536 --max-pixels 1048576 --timeout 120
done
```

图像组从每个进程的请求边界快照读取提案回放计数。首轮及任何发生草稿捕获的配对窗口保留在原始记录中，稳态汇总只用其余匹配窗口。运行脚本每 250 ms 读取一次 NVML 显存占用。该读数来自整卡。worker 的 staging 字节数只覆盖显式输入缓冲区。 [原始图像命令](raw/run-image.sh.gz)

同输入审计将上一个命令的 Python 入口替换为 `research/vela_v2_sglang_proposal_graph_4090/audit.py`。传入 `--limit 8 --requests 8 --concurrency 1 2 8 --warmup 8 --repeats 1 --max-num-seqs 8` 和 `--proposal-graph-batches 1 2 4 8`。每个可捕获批型最多检查 24 轮。用同一位置、噪声 embedding、实时页和私有文本 K/V 运行 eager 和图重放，记录草稿输出误差。计时使用上面的独立进程。 [同输入审计命令](raw/run-audit.sh.gz)

视频复用原始 Video-MME `625`、Decord 和 37,632 视频 token 的描述提示。每次独立启动两个并发请求，每个生成 32 token。该组目标验证器使用 eager，图形状上限为每请求 40,960 个视觉槽位和 2,048 个文本 token。首批捕获计入窗口。 [视频环境](../vela_v2_native_video_4090/REPRODUCE.md) · [原始视频命令](raw/run-video.sh.gz)

```bash
gzip -dc research/vela_v2_sglang_proposal_graph_4090/raw/engine-video.json.gz > "$RESULTS/engine-video.json"
for arm in video-eager video-graph; do
  graph=()
  if [[ "$arm" == video-graph ]]; then graph=(--graph); fi
  python research/vela_v2_sglang_proposal_graph_4090/describe.py "${graph[@]}" \
    --target "$TARGET" --draft "$SGLANG_DRAFT" --video "$VIDEOS/625.mp4" \
    --engine-options "$RESULTS/engine-video.json" --output "$RESULTS/$arm.json"
done

cd research/vela_v2_sglang_proposal_graph_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-sglang-proposal-graph-summary.json
cmp summary.json /tmp/vela-sglang-proposal-graph-summary.json
```
