# 复现学习型目标图的确定性重放

使用 SGLang 0.5.23、RTX 4090、Qwen3-VL-8B-Instruct、发布版 DFlash、BF16 确定性 Triton 与借用视觉页。校准采用 Video-MME 原片 163 与 275 的 128 和 256 帧，留出采用原片 355 与 625 的四个问题、并发 2、每请求 64 token。 [原始视频与环境](../vela_v2_sglang_replay_policy_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_replay_graph_policy_4090"
prior="$PWD/research/vela_v2_sglang_replay_policy_4090"
mkdir -p "$WORK/code" "$WORK/raw"
git archive 5f7cb7052ab327938ac88eb7d75879e98284d561 vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_calibrated_budget_4090/{calibrate.py,fit.py} \
  research/vela_v2_sglang_video_budget_4090/video_qa.py \
  research/vela_v2_sglang_replay_policy_4090/{collect.py,fit.py} \
  research/vela_v2_sglang_replay_graph_policy_4090/run.sh | tar -xf - -C "$WORK/code"
for file in deterministic profiles cal-frames; do
  gzip -dc "$prior/raw/$file.json.gz" >"$WORK/raw/$file.json"
done
runner="$WORK/code/research/vela_v2_sglang_replay_graph_policy_4090/run.sh"
bash "$runner" "$WORK" profile
"$VELA_SGLANG_ENV/bin/python" "$WORK/code/research/vela_v2_sglang_replay_policy_4090/fit.py" \
  --capture-horizon 64 --report "$WORK/raw/calibration.json" \
  --log "$WORK/raw/calibration.log" --output "$WORK/raw/policy.json"
bash "$runner" "$WORK" eager
bash "$runner" "$WORK" graph
```

校准请求仍用八行提交。诊断前向使用同一候选及目标页，按主机同步墙钟测 eager、首次图执行及热重放。每个精确图形状独立捕获一次。稳态报价要求同一总行数下所有宽度分配重复计时，取各分配中位数的最大值。冷价将首次图执行超过热重放的耗时按预设的 64 次重放摊销。两个留出臂读取同一策略包，图臂启用双请求目标图。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-sglang-replay-graph-policy-summary.json
cmp summary.json /tmp/vela-sglang-replay-graph-policy-summary.json
```
