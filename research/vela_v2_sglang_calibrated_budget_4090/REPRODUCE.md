# 复现原生 SGLang 校准预算

在一张 RTX 4090 上用 SGLang 0.5.23、Qwen3-VL-8B-Instruct 与 DFlash 第 75,000 步权重。留出负载使用提交 `3ab108f` 的代码。两臂使用同一 eager FlashInfer 目标、第 33 层的实时视觉路由和 Triton 页上打分。默认草稿块宽为 8。训练侧原始采集早于校准包装载校验，拟合时重新核对完整块行数。 [模型、环境和输入](../vela_v2_sglang_compact_verify_4090/REPRODUCE.md) · [采集源码哈希](raw/calibration-source.sha256.gz)

```bash
mkdir -p "$RESULTS"
gzip -dc research/vela_v2_sglang_calibrated_budget_4090/raw/options.json.gz > "$RESULTS/options.json"
common=(--arm borrowed --draft "$SGLANG_DRAFT" --target "$TARGET" --images-dir "$IMAGES"
  --engine-options "$RESULTS/options.json" --visual-route attention:32:33 --visual-route-backend triton
  --limit 16 --requests 32 --max-model-len 2048 --max-num-seqs 16 --gpu-memory-utilization 0.65
  --new-tokens 24 --min-pixels 65536 --max-pixels 1048576 --timeout 180)

python research/vela_v2_sglang_calibrated_budget_4090/calibrate.py "${common[@]}" \
  --source "$TRAIN" --verify-width-by-visual 0:7:7 --concurrency 1 2 4 8 16 \
  --warmup 0 --repeats 1 --output "$RESULTS/calibration.json" > "$RESULTS/calibration.log" 2>&1
python research/vela_v2_sglang_calibrated_budget_4090/fit.py \
  --report "$RESULTS/calibration.json" --log "$RESULTS/calibration.log" --output "$RESULTS/policy.json"

for run in calibrated-a dense-a dense-b calibrated-b; do
  flags=()
  if [[ "$run" == calibrated-* ]]; then flags=(--verify-calibrated-policy "$RESULTS/policy.json"); fi
  python scripts/benchmark_native_visual_sglang.py "${common[@]}" "${flags[@]}" \
    --source "$HELDOUT" --concurrency 1 8 16 --warmup 8 --repeats 2 --output "$RESULTS/$run.json"
done
```

训练侧实际生成始终验证完整块。诊断前向在已提交前缀和未提交候选上以等宽 2、4、6、8 采集真实目标耗时，实际生成前重新执行完整验证并使用其提交结果。每个实际批型与上下文桶最多采三批。对重复采样的宽度总量取中位数。在线分配允许在同一总量内使用混合宽度，成本来自等宽采样的近似。留出侧在运行前按内容哈希检查图像互斥。 [最终命令与互斥检查](raw/run-final.sh.gz)

边界补丁 `1a4e3fa` 沿用同一校准包，用并发 2 和 8 验证裁切与紧凑路径。 [边界烟测命令](raw/run-safety.sh.gz)

```bash
cd research/vela_v2_sglang_calibrated_budget_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-native-calibrated-summary.json
cmp summary.json /tmp/vela-native-calibrated-summary.json
```
