# 复现原生重放的特征消融

使用 SGLang 0.5.23、RTX 4090、Qwen3-VL-8B-Instruct、发布版 DFlash 与已经实测的 `sglang-native-width-policy-v3`。三个端到端窗口沿用同一确定性 Triton 重放与两个留出视频。 [环境、原片与校准产物](../vela_v2_sglang_replay_policy_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_pool_ablation_4090"
prior="$PWD/research/vela_v2_sglang_replay_policy_4090"
mkdir -p "$WORK/code" "$WORK/raw"
git archive b5866d1c607e416f64d8208bae00a90c8c2239d1 vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py \
  research/vela_v2_sglang_pool_ablation_4090/{always_read_features.py,run.sh} | tar -xf - -C "$WORK/code"
for file in deterministic profiles policy; do
  gzip -dc "$prior/raw/$file.json.gz" >"$WORK/raw/$file.json"
done
bash "$WORK/code/research/vela_v2_sglang_pool_ablation_4090/run.sh" "$WORK"
```

脚本生成总体接受率对照包，仅将校准行的两个特征字段置空并更新校准标识。实时特征运行在专用入口禁用不变宽度判断。其余两臂通过公开入口运行。按实际服务批次归档读取特征与选宽计数。请求顺序、原生 token 化提示和输出 token 逐项核对。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-sglang-pool-ablation-summary.json
cmp summary.json /tmp/vela-sglang-pool-ablation-summary.json
```
