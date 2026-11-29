# 复现 SGLang 混合验证宽度的确定性重放

使用 SGLang 0.5.23、RTX 4090、Qwen3-VL-8B-Instruct 和发布版 DFlash。两臂均使用 BF16 确定性 Triton、eager 目标和同一种借用路由。并发 2，两个 Video-MME 视频各有两道问题，每请求生成 64 token。确定性 AR 输出沿用同引擎的归档控制。 [模型、环境和输入](../vela_v2_sglang_production_decode_replay_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_ragged_decode_replay_4090"
prior="$PWD/research/vela_v2_sglang_production_decode_replay_4090"
mkdir -p "$WORK/code" "$WORK/raw"
git archive bbc58a6a699fc53439c0b9afbea64abd4008da86 vlm_dflash scripts pyproject.toml \
  tests/test_sglang_batched_decode_replay.py research/vela_v2_sglang_video_budget_4090/video_qa.py \
  research/vela_v2_sglang_ragged_decode_replay_4090/run.sh | tar -xf - -C "$WORK/code"
for file in profiles deterministic; do
  gzip -dc "$prior/raw/$file.json.gz" >"$WORK/raw/$file.json"
done
bash "$WORK/code/research/vela_v2_sglang_ragged_decode_replay_4090/run.sh" "$WORK"
```

全宽臂的验证块固定为八行。紧凑臂追加 `--verify-width-by-visual 25000:7:1`，短视频有七个草稿候选和一个锚点，长视频有一个草稿候选和一个锚点。脚本依次启动独立进程，两臂都启用 `--verify-decode-replay`。复算核对长短视频的逐请求直方图、相同原生 token 化提示、接受轮数、服务端物理目标行数和实际 decode 重放计数。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-sglang-ragged-decode-replay-summary.json
cmp summary.json /tmp/vela-sglang-ragged-decode-replay-summary.json
```
