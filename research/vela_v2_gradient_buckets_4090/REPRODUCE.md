# 复现参数梯度分桶对照

使用源提交 `6468478`。Linux 侧需要 PyTorch 2.8.0+cu128，Gloo 和单张约 48 GiB 的 CUDA GPU。权重为发布的 Qwen3-VL-8B DFlash 第 75,000 步版本，真实训练输入是 Video-MME 625 的 135,168 视觉行捕获。配置与此前训练分组试验相同。 [捕获与训练准备](../vela_v2_training_mesh_4090/REPRODUCE.md)

设置 `VELA_ASSET_ROOT` 指向含 `venv`、合约和发布权重的目录，`VELA_LONG_CAPTURE` 指向已捕获的 FeatureStore。以下命令在当前目录运行。

```bash
mkdir -p "$WORK/code" "$WORK/out"
git archive 6468478 vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_gradient_buckets_4090/benchmark_gradients.py | tar -xf - -C "$WORK/code"
gzip -dc raw/run.sh.gz >"$WORK/run.sh"
bash "$WORK/run.sh" "$WORK"
```

训练对照分别走 8 rank 的 Gloo 启动和单卡 NCCL 启动。梯度通信独立试验使用四个 CPU rank，按真实 checkpoint 的训练参数形状生成可逐元素验证的 FP32 梯度。各上限预热一次并测三次，正序和反序交替。每次刷新输入、同步起点和数值核对均在计时外。

```bash
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --output /tmp/vela-gradient-buckets-summary.json
cmp summary.json /tmp/vela-gradient-buckets-summary.json
```
