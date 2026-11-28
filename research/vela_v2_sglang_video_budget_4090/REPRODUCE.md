# 复现原生长视频校准验证预算

主实验使用提交 `c438f41` 的代码、SGLang 0.5.23、Qwen3-VL-8B-Instruct、DFlash 第 75,000 步权重与 RTX 4090。用 FlashInfer eager 目标、第 33 层的视觉查询和 Triton 页上打分。输入使用 448×672 原生采样几何。两个设置分别采 128 和 256 帧，原生视频 token 数分别为 18,816 和 37,632。 [模型、解码器与原片](../vela_v2_native_video_4090/REPRODUCE.md)

```bash
mkdir -p "$RESULTS"
gzip -dc research/vela_v2_sglang_video_budget_4090/raw/options-video.json.gz > "$RESULTS/options-video.json"
common=(--arm borrowed --target "$TARGET" --draft "$SGLANG_DRAFT"
   --visual-route attention:32:33 --visual-route-backend triton --gpu-memory-utilization 0.65 --new-tokens 32)
video=(--video-mme "$ANNOTATIONS" --videos-dir "$VIDEOS" --video-decoder decord
   --video-height 448 --video-width 672 --engine-options "$RESULTS/options-video.json" --max-model-len 40960
   --max-num-seqs 2 --warmup 0 --repeats 1 --timeout 240)

for frames in 128 256; do
  VELA_VIDEO_RUN_CALIBRATION=1 VELA_PROFILE_CONTEXT_BUCKET_TOKENS=4096 \
    python research/vela_v2_sglang_video_budget_4090/video_qa.py "${common[@]}" "${video[@]}" \
      --video-frames "$frames" --video-id 163 --video-id 275 --requests 4 --concurrency 1 2 \
      --verify-width-by-visual 0:7:7 --output "$RESULTS/cal-$frames.json" > "$RESULTS/cal-$frames.log" 2>&1
done

python research/vela_v2_sglang_video_budget_4090/fit_video.py \
  --input "$RESULTS/cal-128.json" "$RESULTS/cal-128.log" \
  --input "$RESULTS/cal-256.json" "$RESULTS/cal-256.log" --output "$RESULTS/policy.json"
for run in 128-dense 128-calibrated 256-calibrated 256-dense; do
  flags=()
  if [[ "$run" == *-calibrated ]]; then flags=(--verify-calibrated-policy "$RESULTS/policy.json"); fi
  python research/vela_v2_sglang_video_budget_4090/video_qa.py "${common[@]}" "${video[@]}" "${flags[@]}" \
    --video-frames "${run%-*}" --video-id 355 --video-id 625 --requests 6 --concurrency 2 \
    --output "$RESULTS/$run.json"
done
```

两段校准原片用于拟合共同的接受率，目标成本按 4,096 token 桶保留各自实测数据。校准采样向量为每请求 2、4、6 或 8 行，实际生成使用完整宽度。留出评测按官方标注问题与选项，另用先回答选项、再解释的提示，评分只认开头的选项标记。该设置用于观测长输入的多轮验证。按原片 ID 与内容哈希检查校准和留出互斥。 [主机命令](raw/run-final.sh.gz)

单请求图像烟测使用上一轮的短图校准包。该实验验证完整宽度画像严格占优时跳过分配特征，原生 KV 和视觉路由仍照常工作。 [短图校准](../vela_v2_sglang_calibrated_budget_4090/REPORT.md) · [烟测命令](raw/run-shortcut.sh.gz)

提交 `f2cf998` 在加载校准包时增加 B1 和 B2 的完整宽度枚举。用相同校准包、原片和提示，在两种帧设置上各发出两个并发请求验证该路径。 [枚举烟测命令](raw/run-invariant.sh.gz)

```bash
cd research/vela_v2_sglang_video_budget_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-video-budget-summary.json
cmp summary.json /tmp/vela-video-budget-summary.json
```
