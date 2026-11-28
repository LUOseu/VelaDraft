# 复现图感知原生验证预算

本实验使用 SGLang 0.5.23、发布版 Qwen3-VL-8B-Instruct 与 DFlash 第 75,000 步草稿权重。配置为直接 Triton、16 行 KV 页、Triton 视觉路由，使用 SGLang 原生贪婪提交。训练侧和留出侧各使用 16 张不同内容哈希的图像。恢复 GPU 主机目录可使用与早期实验相同的数据准备。 [权重和图像准备](../vela_v2_sglang_calibrated_budget_4090/REPRODUCE.md)

训练侧采集使用提交 `84b0051` 的 worker 与提交 `49061ff` 中的 `collect.py`。生产评估和拟合使用 `49061ff`。在包含 `WORK` 与 `EVAL` 的主机上，从当前报告目录执行。

```bash
mkdir -p "$WORK/code" "$WORK/out" "$EVAL/code" "$EVAL/out"
git archive 84b0051 vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_sglang_calibrated_budget_4090/calibrate.py | tar -xf - -C "$WORK/code"
mkdir -p "$WORK/code/research/vela_v2_sglang_graph_budget_4090"
git show 49061ff:research/vela_v2_sglang_graph_budget_4090/collect.py \
  >"$WORK/code/research/vela_v2_sglang_graph_budget_4090/collect.py"
git archive 49061ff vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_sglang_graph_budget_4090/fit.py \
  research/vela_v2_sglang_calibrated_budget_4090/fit.py \
  research/vela_v2_sglang_video_budget_4090/video_qa.py | tar -xf - -C "$EVAL/code"
gzip -dc raw/run-profile.sh.gz >"$WORK/run.sh"
gzip -dc raw/run-eval.sh.gz >"$EVAL/run.sh"
bash "$WORK/run.sh" "$WORK" >"$WORK/out/train.log" 2>&1
cp "$WORK/out/train.json" "$WORK/out/train.log" "$EVAL/out/"
bash "$EVAL/run.sh" "$EVAL"
```

运行脚本读取 `VELA_ASSET_ROOT`、`VELA_SGLANG_ENV` 和 `CUDA_HOME`，按相同主机布局预准备数据、模型、运行依赖与 GPU 锁。拟合只使用训练侧。图策略以实测热图时间和单独的捕获读数定价，捕获开销按 64 轮摊销。延迟表按设备、物理批、512 token 前缀桶和实际总宽度记录。留出主试验使用客户端并发 2、4、8，各两轮，每轮 32 请求。

```bash
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --output /tmp/vela-graph-budget-summary.json
cmp summary.json /tmp/vela-graph-budget-summary.json
```
