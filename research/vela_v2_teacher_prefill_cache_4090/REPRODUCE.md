# 复现主机内存中的冻结教师预填充复用

使用 Qwen3-VL-8B-Instruct 合约与 DFlash 第 75,000 步发布权重。混合面板包含 SA-V `sav_000001` 的 16,896 视觉 token 捕获和 Video-MME `625` 的 33,792 视觉 token 捕获，各处理两次。长视频面板包含 Video-MME `625` 的 67,584 视觉 token 捕获，处理两次。输入沿用原生视频捕获的 48 个答复 token、采样帧和时间戳。 [原生帧和捕获](../vela_v2_video_4090/REPRODUCE.md) · [64K 输入](../vela_v2_long_capture_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export VELA_VIDEO_INPUTS=/path/to/decoded-256-frame-inputs
export VELA_VIDEO_CAPTURES=/path/to/native-capture-summaries
export VELA_LONG_CAPTURES=/path/to/decoded-512-frame-input-and-summary
export VELA_CHECKPOINT_SCRATCH=/path/to/writable-scratch
export WORK=/path/to/fresh-experiment-directory
mkdir -p "$WORK/code"
git archive 3e9c6865e7be9f7c3b893dbd4e8604551d85dfa2 vlm_dflash scripts pyproject.toml \
  research/vela_v2_native_opd_4090/audit_weights.py research/vela_v2_teacher_prefill_cache_4090 \
  | tar -xf - -C "$WORK/code"
bash "$WORK/code/research/vela_v2_teacher_prefill_cache_4090/run.sh" "$WORK"
```

按混合关闭、混合开启、64K 关闭、64K 开启的顺序各启动一次。混合与 64K 缓存逻辑张量预算分别为 11,000 和 13,000 MiB。每臂还需要约 2.35 GiB 临时权重空间。脚本在释放临时文件前比对训练起点并散列每个最终模型张量。同步更新墙钟包含解码数组读入、核对、预处理、必要的主机传输、前后向与 AdamW。每个进程从空缓存开始。

```bash
campaign="$PWD/research/vela_v2_teacher_prefill_cache_4090"
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-prefill-cache-summary.json
cmp summary.json /tmp/vela-prefill-cache-summary.json
```
