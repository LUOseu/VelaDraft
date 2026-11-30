# 复现共享教师按需保留隐藏层

准备 Qwen3-VL-8B-Instruct 的 BF16 权重、对应合约和 DFlash 第 75,000 步权重。32K 使用 SA-V `sav_000001` 和 Video-MME `625` 的 256 帧捕获。64K 使用同一段 Video-MME 的 512 帧捕获，匹配相同的 32,768 行视觉 RoPE 分块设置。各输入按既有捕获核对原始视频、预解码帧、提示 token 和 MRoPE。 [原生视频输入](../vela_v2_video_4090/REPRODUCE.md) · [长视频输入](../vela_v2_long_capture_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export VELA_VIDEO_INPUTS=/path/to/decoded-256-frame-inputs
export VELA_VIDEO_CAPTURES=/path/to/native-32k-capture-summaries
export VELA_LONG_CAPTURES=/path/to/decoded-512-frame-input-and-summary
export WORK=/path/to/fresh-experiment-directory
mkdir -p "$WORK/code"
git archive e8230a4857983a80ae0945b75ba86ccf57f7fa8c vlm_dflash scripts pyproject.toml \
  research/vela_v2_selected_teacher_4090 | tar -xf - -C "$WORK/code"
bash "$WORK/code/research/vela_v2_selected_teacher_4090/run.sh" "$WORK"
```

32K 每个视频单独加载一次模型，两模式各预热一次，再按全量、按需、按需、全量计时。64K 两臂独立进程，各测一次容量。计时窗只覆盖同步教师预填充，草稿始终驻留。额外记录预填充后的实占和逻辑张量字节。每模式选一窗，在计时结束后读取需要的草稿层、最终状态、固定种子提议、树式教师输出及完整投影的哈希。

```bash
gzip -dc research/vela_v2_selected_teacher_4090/raw/source-sha256.txt.gz | shasum -a 256 -c
cd research/vela_v2_selected_teacher_4090
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-selected-teacher-summary.json
cmp summary.json /tmp/vela-selected-teacher-summary.json
```
