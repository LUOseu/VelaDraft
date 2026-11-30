# 复现按请求预算摊销确定性目标图

使用 SGLang 0.5.23、RTX 4090、Qwen3-VL-8B-Instruct、发布版 DFlash 与既有 `sglang-native-width-policy-v4`。沿用 Video-MME 原片 355 和 625、相同两档视觉长度与并发 2。短窗口跑四个请求，每请求最多 64 token。长窗口跑前两个同提示请求，每请求固定生成 256 token，关闭 EOS 和 stop token 提前停止用于压力测试。 [模型、原片和实测价格](../vela_v2_sglang_replay_graph_policy_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_capture_horizon_4090"
prior="$PWD/research/vela_v2_sglang_replay_graph_policy_4090"
mkdir -p "$WORK/code" "$WORK/raw"
git archive e28a99624ddb6f408e0c5da1ac79a32679c8d1b8 vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py \
  research/vela_v2_sglang_capture_horizon_4090/run.sh | tar -xf - -C "$WORK/code"
for file in deterministic profiles policy; do
  gzip -dc "$prior/raw/$file.json.gz" >"$WORK/raw/$file.json"
done
bash "$WORK/code/research/vela_v2_sglang_capture_horizon_4090/run.sh" "$WORK"
```

脚本先运行开启图选项的短窗口，再依次运行长图、长 eager 和长确定性 AR。学习型重放从当前批次最短的剩余输出预算和校准分组中最快的预期进度估算可复用次数。该估计只修改未捕获形状的报价，受策略包中既有摊销期上限约束。已缓存图直接使用实测热价。短臂与固定摊销期归档比较，长臂使用随本实验重新生成的确定性 AR 逐 token 核对。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-sglang-capture-horizon-summary.json
cmp summary.json /tmp/vela-sglang-capture-horizon-summary.json
```
