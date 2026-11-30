# 复现长视频紧凑验证与计时审计

使用 SGLang 0.5.23、Qwen3-VL-8B-Instruct 和 DFlash 第 75,000 步权重。准备 Video-MME 的 355、625 原片和官方标注。使用 decord 从 MP4 采样到 448×672，分别处理 128 和 256 帧。借用视觉 KV 与 `attention:32:33` 页上路由在三臂一致。每臂独立启动引擎，两个客户端请求闭环并发，完成六道题，每题最多 32 个生成 token。 [原片准备](../vela_v2_native_video_4090/REPRODUCE.md) · [答题协议](../vela_v2_sglang_video_budget_4090/REPRODUCE.md)

设置 `VELA_ASSET_ROOT`、`VELA_VIDEO_ASSETS`、`VELA_SGLANG_ENV` 和 `CUDA_HOME` 指向本地资产与环境。启动脚本使用单卡锁，其他环境参数保留在归档中。主负载使用提交 `aa6c1b7`，审计使用提交 `6d6f4e8`。两组均使用 Triton 目标后端。主负载使用默认设备计时设置，审计启用 `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1`。

```bash
mkdir -p "$WORK/code" "$WORK/out" "$AUDIT/code" "$AUDIT/out"
git archive aa6c1b7 vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py | tar -xf - -C "$WORK/code"
git archive 6d6f4e8 vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py \
  research/vela_v2_sglang_compact_graph_4090/audit.py \
  research/vela_v2_sglang_calibrated_budget_4090/fit.py \
  research/vela_v2_sglang_video_compact_graph_4090/audit_video.py | tar -xf - -C "$AUDIT/code"
gzip -dc raw/run-load.sh.gz >"$WORK/run.sh"
gzip -dc raw/run-audit.sh.gz >"$AUDIT/run.sh"
bash "$WORK/run.sh" "$WORK" 256-graph 128-dense 128-eager 128-graph 256-eager 256-dense
bash "$AUDIT/run.sh" "$AUDIT"
```

审计用原片 625 的两道题，保留原生验证器的接受和提交。比较三个真实前向：6 行紧凑 eager、同图形状的 8 行补齐 eager、8 行图重放。重放前恢复参考前向已写入的真实槽位，逐层核对有效 K/V 和省略槽位。计时由同流 CUDA event 读出，独立于负载墙钟窗口。

```bash
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --output /tmp/vela-video-compact-summary.json
cmp summary.json /tmp/vela-video-compact-summary.json
```
