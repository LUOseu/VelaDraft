# 复现 SGLang worker 确定性 decode 重放

使用 SGLang 0.5.23、RTX 4090、Qwen3-VL-8B-Instruct 和发布版 DFlash。两种固定验证宽度分别在真实混合视频并发 2 下运行四道同提示题，每题生成 64 token。确定性 AR 与原验证路径沿用先前实验归档。 [模型和资产](../vela_v2_sglang_video_deterministic_4090/REPRODUCE.md) · [参考原始数据](../vela_v2_sglang_batched_decode_replay_4090/raw)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_production_decode_replay_4090"
prior="$PWD/research/vela_v2_sglang_batched_decode_replay_4090"
mkdir -p "$WORK/code" "$WORK/raw"
git archive 7437084 vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py | tar -xf - -C "$WORK/code"
git archive fe5da7d22d7a6a7e3f51848e9564d2c7420233dd \
  vlm_dflash/serving/{sglang_worker.py,_sglang_decode_replay.py,_sglang_decode_replay_triton.py} \
  scripts/benchmark_native_visual_sglang.py tests/test_sglang_batched_decode_replay.py \
  research/vela_v2_sglang_production_decode_replay_4090/run.sh | tar -xf - -C "$WORK/code"
for file in profiles deterministic; do
  gzip -dc "$prior/raw/$file.json.gz" >"$WORK/raw/$file.json"
done
bash "$WORK/code/research/vela_v2_sglang_production_decode_replay_4090/run.sh" "$WORK"
```

脚本通过公开的 `--verify-decode-replay` 启用 worker，并检查 CUDA 索引打包。报告从引擎统计读取实际执行的批次和行数，核对与原生验证轮数一致，再按相同原生 token 化提示比较完整输出。两组吞吐各来自一个包含输入、预填充和生成的请求窗口。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-production-decode-replay-summary.json
cmp summary.json /tmp/vela-production-decode-replay-summary.json
```
