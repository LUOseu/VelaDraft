# 复现原生 SGLang 逐请求验证预算

使用提交 `9b9cbc0` 的服务代码、SGLang 0.5.23、Qwen3-VL-8B-Instruct、DFlash 第 75,000 步权重和一张 49,140 MiB RTX 4090。原生目标使用 eager FlashInfer，两个 DFlash 路径均使用相同的实时视觉路由与 Triton 打分。保持草稿块宽为 8。对照组验证 8 行。分桶组用 `256:5:2`，低于 256 个视觉 token 时验证 1 个锚点和 5 个草稿提议，其余请求验证 1 个锚点和 2 个草稿提议。 [模型、环境和输入](../vela_v2_sglang_paged_route_4090/REPRODUCE.md)

```bash
mkdir -p "$RESULTS"
gzip -dc research/vela_v2_sglang_compact_verify_4090/raw/options.json.gz > "$RESULTS/options.json"
for name in compact-a dense-a dense-b compact-b ar; do
  arm=borrowed
  flags=(--draft "$SGLANG_DRAFT" --visual-route attention:32:33 --visual-route-backend triton)
  case "$name" in
    compact-*) flags+=(--verify-width-by-visual 256:5:2) ;;
    ar) arm=ar; flags=() ;;
  esac
  python scripts/benchmark_native_visual_sglang.py --arm "$arm" "${flags[@]}" \
    --target "$TARGET" --source "$SOURCE" --images-dir "$IMAGES" \
    --engine-options "$RESULTS/options.json" --output "$RESULTS/$name.json" \
    --limit 16 --requests 32 --concurrency 1 8 16 --warmup 8 --repeats 2 \
    --max-model-len 2048 --max-num-seqs 16 --gpu-memory-utilization 0.65 --new-tokens 24 \
    --min-pixels 65536 --max-pixels 1048576 --timeout 120
done
```

同输入审计额外执行固定宽度目标前向，并按紧凑布局比较目标 top‑1。审计计时令两条目标路径都在 event 内准备注意力元数据，独立于负载测试。按实际物理批型记录行数和持续时间。 [原始负载命令](raw/run.sh.gz) · [同输入审计](raw/run-audit.sh.gz)

```bash
cd research/vela_v2_sglang_compact_verify_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-compact-verify-summary.json
cmp summary.json /tmp/vela-compact-verify-summary.json
```
