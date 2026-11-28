# 复现图感知长视频验证预算

使用 SGLang 0.5.23、约 48 GiB RTX 4090、Qwen3-VL-8B-Instruct 和 DFlash 第 75,000 步发布权重。目标后端为直接 Triton，KV 页宽 16，视觉 KV 借用与 Triton 页上路由沿用短图策略。视频设置为 MP4 原生 decord 解码、448×672、128 或 256 帧。先用原片 163、275 校准，再对原片 355、625 的六道留出问题做并发 2 的闭环评估。每个评估请求生成至多 32 token。 [原片准备](../vela_v2_native_video_4090/REPRODUCE.md) · [前次静态图对照](../vela_v2_sglang_video_compact_graph_4090/REPRODUCE.md)

脚本可用 `VELA_ASSET_ROOT`、`VELA_VIDEO_ASSETS`、`VELA_SGLANG_ENV` 和 `CUDA_HOME` 指向本地资产及工具链。以下命令在本目录运行。先为 `WORK`、`SMOKE` 选两个空目录。

```bash
mkdir -p "$WORK/code" "$WORK/out" "$SMOKE/code" "$SMOKE/out"
git archive 69e5e61 vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_sglang_calibrated_budget_4090 \
  research/vela_v2_sglang_graph_budget_4090 \
  research/vela_v2_sglang_video_budget_4090/video_qa.py \
  research/vela_v2_sglang_video_graph_budget_4090 | tar -xf - -C "$WORK/code"
git archive c6e9035 vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_sglang_calibrated_budget_4090/fit.py \
  research/vela_v2_sglang_video_budget_4090/video_qa.py | tar -xf - -C "$SMOKE/code"
gzip -dc raw/run-profile.sh.gz >"$WORK/run-profile.sh"
gzip -dc raw/run-eval.sh.gz >"$WORK/run-eval.sh"
gzip -dc raw/run-shortcut.sh.gz >"$SMOKE/run.sh"
bash "$WORK/run-profile.sh" "$WORK"
bash "$WORK/run-eval.sh" "$WORK" && printf '0\n' >"$WORK/out/eval-campaign.exit"
bash "$SMOKE/run.sh" "$SMOKE" "$WORK"
```

采集进程在原生贪婪请求的完整宽度 rollout 中测量同前缀和同候选的不同执行成本。拟合时 4,096 token 为上下文桶，首次捕获按 64 轮摊销。各帧数的成本表分开保留，接受前缀模型使用两档的实际观测共同拟合。冷缓存烟测沿用同一策略包和留出题目。

```bash
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --output /tmp/vela-video-graph-budget-summary.json
cmp summary.json /tmp/vela-video-graph-budget-summary.json
```
