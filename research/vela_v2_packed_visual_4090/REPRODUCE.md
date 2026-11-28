# 复现视觉特征缓冲对照

使用 Video-MME 625 的 135,168 视觉行捕获、Qwen3-VL-8B 的 DFlash 第 75,000 步权重和单张约 48 GiB RTX 4090。Linux 环境为 PyTorch 2.8.0+cu128。运行脚本读取 `VELA_ASSET_ROOT`、`VELA_LONG_CAPTURE` 和单卡锁。 [原始捕获](../vela_v2_long_capture_4090/REPRODUCE.md) · [混合精度准备](../vela_v2_sharded_bf16_4090/REPRODUCE.md)

基线为 `11e1742`，完整优化为 `35f1c90`。脚本在基线上构造只释放上批特征的中间对照。所有运行使用同一合约、特征、锚点种子、1,024 行视觉分块和 64 MiB 参数梯度分桶。每个独立进程执行四步。BF16 主对照正反序各一次，只释放对照为一次独立运行。FP32 跑一组配对。每轮用后 3 步汇总时间，显存峰值用全部步。

```bash
mkdir -p "$WORK/base" "$WORK/release" "$WORK/packed" "$WORK/out"
git archive 11e1742 vlm_dflash scripts tests pyproject.toml | tar -xf - -C "$WORK/base"
cp -a "$WORK/base/." "$WORK/release/"
git archive 35f1c90 vlm_dflash scripts tests pyproject.toml | tar -xf - -C "$WORK/packed"
gzip -dc raw/run.sh.gz >"$WORK/run.sh"
bash "$WORK/run.sh" "$WORK" && printf '0\n' >"$WORK/out/campaign.exit"
```

输入阶段的独立显存探针用 BF16 各执行两步，包含基线和只释放配置。下列命令复用主实验目录。探针不参与主表的计时。

```bash
for variant in base release; do
  path="$WORK/$variant/research/vela_v2_packed_visual_4090"
  mkdir -p "$path"
  cp probe_input.py "$path/"
done
gzip -dc raw/run-probe.sh.gz >"$WORK/run-probe.sh"
bash "$WORK/run-probe.sh" "$WORK"
```

```bash
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --output /tmp/vela-packed-visual-summary.json
cmp summary.json /tmp/vela-packed-visual-summary.json
```
