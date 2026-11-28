# 复现整段确定性 decode 重放

使用 SGLang 0.5.23、RTX 4090、Qwen3-VL-8B-Instruct 和原有 DFlash。输入沿用确定性模式实验中的两档原生视频、四道题、并发 2 和每题 64 token。参考结果为此前收集的同模式 AR 和原生两档块宽验证。 [模型和资产设置](../vela_v2_sglang_video_deterministic_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_batched_decode_replay_4090"
prior="$PWD/research/vela_v2_sglang_video_deterministic_4090"
mkdir -p "$WORK/code" "$WORK/raw"
git archive 68e0a6022e0abeef0b57e6f6ef6ee959c6b651ae vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py | tar -xf - -C "$WORK/code"
git archive 8b58ba9ef3997f699bb017808a05150f1d398c48 \
  research/vela_v2_sglang_batched_decode_replay_4090 tests/test_sglang_batched_decode_replay.py \
  | tar -xf - -C "$WORK/code"
for file in profiles deterministic; do
  gzip -dc "$prior/raw/$file.json.gz" >"$WORK/raw/$file.json"
done
bash "$WORK/code/research/vela_v2_sglang_batched_decode_replay_4090/run.sh" "$WORK"
```

脚本在隔离的服务目录启用实验重放，运行实际 CUDA 索引测试和 2 行、8 行两组续写。重放在每个验证批生成各候选查询的因果 KV 索引，使用原生确定性 decode。各层复用同一份批内索引。检查运行日志的逐批行数和服务侧验证轮数，并按相同 token 化提示对齐参考。计时包含请求输入、预填充及生成，进程启动单独处理。与旧参考的速度对照各是一轮实机窗口。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-batched-decode-replay-summary.json
cmp summary.json /tmp/vela-batched-decode-replay-summary.json
```
