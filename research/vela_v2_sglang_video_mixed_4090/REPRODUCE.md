# 复现单实例混合长度原生视频推理

使用 SGLang 0.5.23、Qwen3-VL-8B-Instruct 和同目标 DFlash。目标注意力用 Triton，KV 页宽 16。拿 Video-MME 原片 `355` 和 `625`，在同一原生服务中使用 448×672、0.25 fps 和 128–256 帧的采样上下限。这两段原片分别得到 128 和 256 帧，对应 18,816 和 37,632 个视觉 token。运行时核对每个请求的原生占位符、时间组与解码计数。 [原始视频和 SGLang 环境](../vela_v2_native_video_4090/REPRODUCE.md) · [策略包来源](../vela_v2_sglang_video_graph_budget_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_video_mixed_4090"
mkdir -p "$WORK/code" "$WORK/raw"
git archive 68e0a6022e0abeef0b57e6f6ef6ee959c6b651ae vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py research/vela_v2_sglang_video_mixed_4090 \
  | tar -xf - -C "$WORK/code"
gzip -dc research/vela_v2_sglang_video_graph_budget_4090/raw/policy.json.gz >"$WORK/raw/policy.json"
bash "$WORK/code/research/vela_v2_sglang_video_mixed_4090/run.sh" "$WORK"
bash "$campaign/repeat_ar.sh" "$WORK"
```

每臂各启动一个新服务，客户端并发 2，固定顺序提供四道相同问题，每题最多生成 64 token。使用此前的先选项后解释提示。完整宽度和图感知均使用相同的视觉 KV 借用与页上注意力路由。图感知复用既有的成本和接受率包，校准原片 163、275 与本次两段原片的内容哈希互斥。启动和模型加载在吞吐窗口之外。双请求池驻留量来自 SGLang 调度日志，重叠时长来自实测流式 token 到达区间。

```bash
campaign="$PWD/research/vela_v2_sglang_video_mixed_4090"
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-sglang-mixed-summary.json
cmp summary.json /tmp/vela-sglang-mixed-summary.json
```
