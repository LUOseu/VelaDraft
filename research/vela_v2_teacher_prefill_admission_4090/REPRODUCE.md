# 复现受限内存下的教师缓存写入策略

使用 Qwen3-VL-8B-Instruct、同一目标合约和 DFlash 第 75,000 步发布权重。训练面板交替使用 SA-V `sav_000001` 的 16,896 视觉 token 捕获与 Video-MME `625` 的 33,792 视觉 token 捕获，各消费两次。原生视频帧、答复和时间信息沿用之前的捕获。 [输入准备](../vela_v2_video_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export VELA_VIDEO_INPUTS=/path/to/decoded-video-inputs
export VELA_VIDEO_CAPTURES=/path/to/native-capture-summaries
export VELA_CHECKPOINT_SCRATCH=/path/to/writable-scratch
export WORK=/path/to/fresh-experiment-directory
mkdir -p "$WORK/code"
git archive 6e16854308b0a90d97af5d34f4b2bd9bffe0e967 vlm_dflash scripts pyproject.toml \
  research/vela_v2_native_opd_4090/audit_weights.py research/vela_v2_teacher_prefill_admission_4090 \
  | tar -xf - -C "$WORK/code"
bash "$WORK/code/research/vela_v2_teacher_prefill_admission_4090/run.sh" "$WORK"
```

四臂依次关闭缓存、使用 6,200 MiB LRU、使用同预算且窗口为 4 的前瞻策略、使用 11,000 MiB LRU。每臂从空缓存和相同权重出发。同步更新计时覆盖读入、冻结教师、主机传输、草稿前后向及真实 AdamW；权重保存与审计在窗口外。每臂需要约 2.35 GiB 临时权重空间。

```bash
campaign="$PWD/research/vela_v2_teacher_prefill_admission_4090"
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-prefill-admission-summary.json
cmp summary.json /tmp/vela-prefill-admission-summary.json
```
