# 复现原生视频续训后的留出接受长度

训练使用 Video-MME `625` 和 Qwen3-VL-8B-Instruct 的原生 32K、64K 捕获，初始化为 DFlash 第 75,000 步发布权重。留出视频由 SA-V `sav_000001` 和 Video-MME `163`、`355` 三段原片构成。三段各读 128 帧、16,896 个原生视觉 token，以同一描述提示生成最多 32 个 token。每段的目标单独执行 HF 贪婪生成，草稿使用同版本 HF 逐 token 验证，保存输出 token、逐轮接受事件和源哈希。 [训练输入](../vela_v2_native_opd_4090/REPRODUCE.md) · [留出原片来源](raw/source-selection.json.gz)

准备已归档的 Video-MME 原片目录，需含 `163.mp4`、`355.mp4`、`selection.json` 和 `native_media_probe.json`。后两份来自原生视频记录。确保 PATH 中有 FFmpeg。SA-V 复用既有原生视频实验的预解码帧和元数据。

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export VELA_VIDEO_INPUTS=/path/to/sav-and-625-decoded-inputs
export VELA_VIDEO_CAPTURES=/path/to/native-32k-capture-summaries
export VELA_LONG_CAPTURES=/path/to/decoded-512-frame-input-and-summary
export VELA_CHECKPOINT_SCRATCH=/path/to/writable-scratch
export VELA_MME_PANEL_MEDIA=/path/to/cached-official-videomme-clips
export WORK=/path/to/fresh-experiment-directory
mkdir -p "$WORK/code"
git archive 8efd1861ebdf042ddae466230100d0835bccd49c vlm_dflash scripts pyproject.toml \
  research/vela_v2_native_opd_4090/audit_weights.py research/vela_v2_native_opd_holdout_4090 \
  | tar -xf - -C "$WORK/code"
"$VELA_ASSET_ROOT/venv/bin/python" "$WORK/code/research/vela_v2_native_opd_holdout_4090/prepare_panel.py" \
  "$WORK/panel" "$VELA_MME_PANEL_MEDIA" "$VELA_VIDEO_INPUTS" \
  "$VELA_VIDEO_CAPTURES/625-32k/capture_summary.json"
bash "$WORK/code/research/vela_v2_native_opd_holdout_4090/run.sh" "$WORK"
```

32K 两臂共享 27 秒同步更新预算和 8 步规划 horizon。每臂在第一次跨越预算的完整更新后停止，记录实际跨越时间和更新数。64K 使用固定两步和有界教师 MLP。单臂需要约 2.35 GiB 临时权重空间，脚本审计并测量同一最终权重后释放临时空间。训练用时包含媒体处理、预填充、分支教师、草稿反向和 AdamW。启动、保存及评估时间另行记录或保留原始日志。

```bash
campaign="$PWD/research/vela_v2_native_opd_holdout_4090"
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-native-holdout-summary.json
cmp summary.json /tmp/vela-native-holdout-summary.json
```
