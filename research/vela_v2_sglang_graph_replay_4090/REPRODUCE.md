# 复现紧凑验证图的确定性 decode 重放

使用 SGLang 0.5.23、RTX 4090、Qwen3-VL-8B-Instruct 与发布版 DFlash。三个窗口均采用 BF16 确定性 Triton、借用视觉 KV、同一两档宽度规则和并发 2。沿用 Video-MME 视频 355 与 625 及每条请求 64 个新 token 的评估口径。 [原片、模型与环境](../vela_v2_sglang_ragged_decode_replay_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
export EXACT=/path/to/fresh-exact-graph-directory
campaign="$PWD/research/vela_v2_sglang_graph_replay_4090"
prior="$PWD/research/vela_v2_sglang_ragged_decode_replay_4090"
mkdir -p "$WORK/code" "$WORK/raw" "$EXACT/code" "$EXACT/raw"
git archive 82b7646081c2b80223f455096529f01efa5ef116 vlm_dflash scripts pyproject.toml \
  tests/test_sglang_batched_decode_replay.py research/vela_v2_sglang_video_budget_4090/video_qa.py \
  research/vela_v2_sglang_graph_replay_4090/run.sh | tar -xf - -C "$WORK/code"
git archive 8364596f5fd794b1cfd4c8afaced1bbc16deed54 vlm_dflash scripts pyproject.toml \
  tests/test_sglang_batched_decode_replay.py research/vela_v2_sglang_video_budget_4090/video_qa.py \
  research/vela_v2_sglang_graph_replay_4090/run.sh | tar -xf - -C "$EXACT/code"
for file in profiles deterministic; do
  gzip -dc "$prior/raw/$file.json.gz" >"$WORK/raw/$file.json"
  cp "$WORK/raw/$file.json" "$EXACT/raw/$file.json"
done
bash "$WORK/code/research/vela_v2_sglang_graph_replay_4090/run.sh" "$WORK"
bash "$EXACT/code/research/vela_v2_sglang_graph_replay_4090/run.sh" "$EXACT" graph
```

短请求验证 4 行，长请求验证 2 行。图臂额外使用 `--compact-target-graph-batches 2`。初始双请求图桶有八行容量，实际行之后的填充写到保留的 sink 页。精确行数图按实际六行捕获，输出在归档中命名为 `exact`。单请求经过 eager。归档核对实际请求宽度、有效重放行、填充行及与同引擎确定性 AR 的输出一致性。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
(cd "$EXACT/code" && gzip -dc "$campaign/raw/exact-source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-sglang-graph-replay-summary.json
cmp summary.json /tmp/vela-sglang-graph-replay-summary.json
```
