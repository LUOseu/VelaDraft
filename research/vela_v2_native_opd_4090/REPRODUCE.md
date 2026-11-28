# 复现原生视频 OPD 续训

准备 Qwen3-VL-8B-Instruct、对应合约和 DFlash 第 75,000 步权重。32K 使用 Video-MME `625` 的 256 帧版本，64K 使用同一视频的 512 帧版本。两档使用已捕获的 48 个答复 token。脚本按 capture 摘要核对原视频身份、预解码帧的 SHA-256、采样时间、提示 token 和视频网格。 [视频输入准备](../vela_v2_video_4090/REPRODUCE.md) · [长视频输入](../vela_v2_long_capture_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export VELA_VIDEO_INPUTS=/path/to/decoded-256-frame-inputs
export VELA_VIDEO_CAPTURES=/path/to/native-32k-capture-summaries
export VELA_LONG_CAPTURES=/path/to/decoded-512-frame-input-and-summary
export VELA_CHECKPOINT_SCRATCH=/path/to/writable-scratch
export WORK=/path/to/fresh-experiment-directory
export WORK_CHUNK=/path/to/fresh-chunked-experiment-directory
campaign="$PWD/research/vela_v2_native_opd_4090"
mkdir -p "$WORK/code"
git archive 3761acf77e80a8456a1b4b79229da0c3ab0f96ac vlm_dflash scripts pyproject.toml \
  research/vela_v2_native_opd_4090 | tar -xf - -C "$WORK/code"
gzip -dc "$campaign/raw/run-main.sh.gz" > "$WORK/run-main.sh"
gzip -dc "$campaign/raw/run-steady.sh.gz" > "$WORK/run-steady.sh"
bash "$WORK/run-main.sh" "$WORK"
bash "$WORK/run-steady.sh" "$WORK" 64k-steady

mkdir -p "$WORK_CHUNK/code"
git archive dacb09df4586fffc7785de1b6b4bec194e8ab4d1 vlm_dflash scripts pyproject.toml \
  research/vela_v2_native_opd_4090 | tar -xf - -C "$WORK_CHUNK/code"
bash "$WORK_CHUNK/code/research/vela_v2_native_opd_4090/run.sh" "$WORK_CHUNK" 64k-chunk 32k-chunk
```

前三臂依次为 32K 缓存串行两步、32K 树式两步、64K 树式一步。附加臂让 64K 树式试跑连续两步。MLP 分块后，64K 与 32K 分别连续训练两步，教师预填充 MLP 的行上限为 8,192。每步用四个锚点，每锚点在线采两条长度为 7 的提议。草稿 BF16、FP32 master 和 fused AdamW 共享同一训练入口。每臂在 scratch 暂存初始权重和最终权重，约需 2.35 GiB。脚本在清理临时目录前审计所有张量并保存哈希。同步更新时间包含媒体输入处理、教师前向、草稿前反向与 AdamW，checkpoint 保存和离线哈希在窗口之外。

```bash
(cd "$WORK_CHUNK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-native-opd-summary.json
cmp summary.json /tmp/vela-native-opd-summary.json
```
