# 复现确定性重放的学习型验证预算

使用 SGLang 0.5.23、RTX 4090、Qwen3-VL-8B-Instruct 与发布版 DFlash。原生 BF16 Triton、每页 16 个槽位，使用确定性 eager decode 重放和同一借用路由。Video-MME 原片 163 与 275 用于拟合，355 与 625 用于留出评估。校准采集器识别两段原片的原生总帧数，分别显式请求 128 与 256 个采样帧。评估使用原生 FPS 与帧数上限的既有混合配置。 [环境与视频输入](../vela_v2_sglang_ragged_decode_replay_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_replay_policy_4090"
prior="$PWD/research/vela_v2_sglang_ragged_decode_replay_4090"
mkdir -p "$WORK/code" "$WORK/raw"
git archive 410b96b2e6d0d4645f60616db4bb7c136359fcbd vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_calibrated_budget_4090/{calibrate.py,fit.py} \
  research/vela_v2_sglang_video_budget_4090/video_qa.py \
  research/vela_v2_sglang_replay_policy_4090/{collect.py,fit.py,run.sh} | tar -xf - -C "$WORK/code"
for file in deterministic profiles; do
  gzip -dc "$prior/raw/$file.json.gz" >"$WORK/raw/$file.json"
done
gzip -dc "$campaign/raw/cal-frames.json.gz" > "$WORK/raw/cal-frames.json"
runner="$WORK/code/research/vela_v2_sglang_replay_policy_4090"
bash "$runner/run.sh" "$WORK" profile
"$VELA_SGLANG_ENV/bin/python" "$runner/fit.py" --report "$WORK/raw/calibration.json" \
  --log "$WORK/raw/calibration.log" --output "$WORK/raw/policy.json"
bash "$runner/run.sh" "$WORK" evaluate
```

校准请求继续用八行全宽提交。诊断前向用同批输入、原候选与原生 KV 页，按 4,096 token 的前缀长度量化后，联合全部请求的桶作为画像键。每个总槽数只有在全部宽度分配都重复计时后才进入画像，价格取各分配中位数的最大值。首个诊断批次用于预热。留出评估在独立进程读取拟合产物，未覆盖的批内前缀组合使用全宽。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-sglang-replay-policy-summary.json
cmp summary.json /tmp/vela-sglang-replay-policy-summary.json
```
