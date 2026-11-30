# 复现四原片三轮训练的教师缓存对照

使用 Qwen3-VL-8B-Instruct 和同目标的 DFlash 第 75,000 步发布权重。面板包含 SA-V `sav_000001`、Video-MME `163`、`355` 的 128 帧版本，以及 Video-MME `625` 的 256 帧版本。163 和 355 的解码数组和时间戳来自已有媒体准备，需在下面的 `prepare.sh` 步骤重新生成正式捕获参考。该步骤输出答复及摘要，使用 `--summary-only`。 [原生视频输入准备](../vela_v2_video_4090/REPRODUCE.md) · [163 与 355 的原片和解码流程](../vela_v2_native_opd_holdout_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export VELA_VIDEO_INPUTS=/path/to/decoded-sav-and-625-inputs
export VELA_ADDITIONAL_VIDEO_INPUTS=/path/to/decoded-163-and-355-inputs
export VELA_VIDEO_CAPTURES=/path/to/native-capture-summaries
export VELA_CHECKPOINT_SCRATCH=/path/to/writable-scratch
export WORK=/path/to/fresh-experiment-directory
mkdir -p "$WORK/code"
git archive 50d07d27aae68935d9172f9c3a4a52960182e42d vlm_dflash scripts pyproject.toml \
  research/vela_v2_native_opd_4090/audit_weights.py research/vela_v2_teacher_prefill_multiclip_4090 \
  | tar -xf - -C "$WORK/code"
bash "$WORK/code/research/vela_v2_teacher_prefill_multiclip_4090/prepare.sh" "$WORK"
bash "$WORK/code/research/vela_v2_teacher_prefill_multiclip_4090/run.sh" "$WORK"
```

三臂分别关闭缓存、启用 9,200 MiB LRU、在同预算下前瞻 8 个可训练参考。各自用独立进程，固定种子 42，完成同样的 12 步 BF16 树式 OPD。同步更新时间包含输入准备、必要的主机传输、教师、草稿前反向和 fused AdamW。保存、权重哈希和数据准备在窗口外。每臂约需 2.35 GiB 临时权重空间。训练日志中的主机数据是缓存张量字节。

```bash
campaign="$PWD/research/vela_v2_teacher_prefill_multiclip_4090"
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-prefill-multiclip-summary.json
cmp summary.json /tmp/vela-prefill-multiclip-summary.json
```
