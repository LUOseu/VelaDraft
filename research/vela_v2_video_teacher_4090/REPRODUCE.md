# 复现原生视频共享分支教师

准备 Qwen3-VL-8B-Instruct、相同目标合约及 DFlash 第 75,000 步发布权重。SA-V `sav_000001` 与 Video-MME `625` 分别使用 128 和 256 帧。两档沿用既有捕获的目标答案，逐份核对原始视频、预解码帧、提示词 token 和三轴 MRoPE。捕获过程见原生视频记录。 [原生视频输入准备](../vela_v2_video_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export VELA_VIDEO_INPUTS=/path/to/sav-and-625-decoded-inputs
export VELA_VIDEO_CAPTURES=/path/to/sav-and-625-capture-summaries
export WORK=/path/to/fresh-experiment-directory
mkdir -p "$WORK/code"
git archive 71286c96786f453598a09586280aaba7cfee9724 vlm_dflash scripts pyproject.toml \
  research/vela_v2_video_teacher_4090/run.sh | tar -xf - -C "$WORK/code"
bash "$WORK/code/research/vela_v2_video_teacher_4090/run.sh" "$WORK"
```

输入目录名与脚本里的 `sav`、`625` 文件前缀对应。每份捕获从四个监督锚点各抽两条长度为 7 的 DFlash 提议，固定同一提议供所有教师路径消费。两臂分别进行一次视频及文本预填充，随后缓存串行或一次树式后缀解码，再做完整词表投影。同步墙钟分别覆盖上述三段，预解码、媒体预处理、草稿采样及独立数值对照在计时之外。每份捕获预热一次，正序和反序各测一次。独立字面前向逐分支重建视频前缀，仅用于比较 BF16 隐状态和词表 top‑1。

```bash
gzip -dc research/vela_v2_video_teacher_4090/raw/source-sha256.txt.gz | shasum -a 256 -c
cd research/vela_v2_video_teacher_4090
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-video-teacher-summary.json
cmp summary.json /tmp/vela-video-teacher-summary.json
```
