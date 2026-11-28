# 复现确定性执行与窄块验证对照

沿用同一 RTX 4090 和 SGLang 0.5.23 混合视频负载。Qwen3-VL-8B-Instruct 读取 Video-MME `355`、`625`，在同一实例中处理 18,816 和 37,632 个视觉 token，闭环并发 2，四个请求各生成 64 个 token。普通 AR 和普通宽度 8 借用取自此前测量。 [模型与媒体设置](../vela_v2_sglang_video_mixed_4090/REPRODUCE.md) · [旧校准包来源](../vela_v2_sglang_video_graph_budget_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_video_deterministic_4090"
prior="$PWD/research/vela_v2_sglang_video_mixed_4090"
mkdir -p "$WORK/code" "$WORK/code-guard" "$WORK/raw"
gzip -dc "$prior/raw/options.json.gz" >"$WORK/raw/options.json"
gzip -dc "$prior/raw/profiles.json.gz" >"$WORK/raw/profiles.json"
gzip -dc research/vela_v2_sglang_video_graph_budget_4090/raw/policy.json.gz >"$WORK/raw/legacy-policy.json"
git archive 68e0a6022e0abeef0b57e6f6ef6ee959c6b651ae vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py | tar -xf - -C "$WORK/code"
cp -R "$WORK/code/." "$WORK/code-guard/"
git archive a296f8e582f99da5fe1156c7d9363716cfbca75a vlm_dflash/serving/_sglang_verify_budget.py \
  | tar -xf - -C "$WORK/code-guard"
bash "$campaign/run.sh" "$WORK"
bash "$campaign/guard_smoke.sh" "$WORK"
bash "$campaign/det_narrow.sh" "$WORK"
```

确定性模式通过原生 `enable_deterministic_inference` 开关启用，仍使用 Triton 目标后端。窄块使用 `--speculative-tokens 1`，包含锚点在内共两行。所有借用臂保持同一视觉路由。逐 token 对照分别使用普通 AR 和确定性 AR，独立留存两种 AR 之间的差异。错配测试验证普通校准包会在确定性服务启动时拒绝。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
(cd "$WORK/code-guard" && gzip -dc "$campaign/raw/guard-source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-native-deterministic-summary.json
cmp summary.json /tmp/vela-native-deterministic-summary.json
```
