# 复现混合视频原生 AR 的首差诊断

输入、服务参数、样本顺序与此前 4090 混合视频实验相同。使用 Video-MME `355` 和 `625`、18,816 和 37,632 个视觉 token、原生闭环并发 2、四道题各生成 64 token。保留此前独立复跑一致的原生 AR 结果作为普通推理参考。 [输入与环境](../vela_v2_sglang_video_mixed_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_video_native_parity_4090"
prior="$PWD/research/vela_v2_sglang_video_mixed_4090"
mkdir -p "$WORK/code" "$WORK/code-logprobs" "$WORK/raw"
gzip -dc "$prior/raw/options.json.gz" >"$WORK/raw/options.json"
gzip -dc "$prior/raw/profiles.json.gz" >"$WORK/raw/profiles.json"
git archive 68e0a6022e0abeef0b57e6f6ef6ee959c6b651ae vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py | tar -xf - -C "$WORK/code"
git archive 90ab3720caa8b23d74d0c379107fe9d0fbe8bf1c vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py | tar -xf - -C "$WORK/code-logprobs"
bash "$campaign/run.sh" "$WORK" projected borrowed-unrouted
bash "$campaign/run_logits.sh" "$WORK" ar-logprobs projected-logprobs borrowed-logprobs
```

标准投影模式启用已有的 Qwen3-VL 隐藏层捕获适配，仍使用上游 DFlash worker 和独立投影草稿 K/V。移除此必要适配的启动尝试也已归档。诊断模式请求每个输出位置的前两名原生 logprob，并以流中的累计输出索引对齐。这个选项让 DFlash 执行完整 verifier logits 路径，诊断结果单独与同样请求 logprob 的原生 AR 比对。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/plain-source-sha256.txt.gz" | shasum -a 256 -c)
(cd "$WORK/code-logprobs" && gzip -dc "$campaign/raw/logprob-source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-native-parity-summary.json
cmp summary.json /tmp/vela-native-parity-summary.json
```
