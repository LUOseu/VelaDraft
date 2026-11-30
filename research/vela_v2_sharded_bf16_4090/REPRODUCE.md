# 复现视觉分片 BF16 对照

实现提交为 `eae078a`。真实 CUDA 对照用单张约 48 GiB RTX 4090、Qwen3-VL-8B 的发布 DFlash 权重和 Video-MME 625 的同一份 135,168 行捕获。CPU Gloo 复测连接 Video-MME 625 与 SA-V 的 33,792 行捕获，在两个数据组各分配一段。Linux 环境为 PyTorch 2.8.0+cu128。 [视频捕获](../vela_v2_long_capture_4090/REPRODUCE.md) · [双视频 FeatureStore 准备](../vela_v2_training_mesh_4090/REPRODUCE.md)

在本目录设置 `VELA_ASSET_ROOT`、`VELA_LONG_CAPTURE` 和 `VELA_LINKED_CAPTURE` 后执行。初始化权重、样本、每步锚点种子、64 MiB 梯度分桶和 1,024 行视觉分块在 CUDA 两臂一致。启动顺序为 FP32、BF16、BF16、FP32，每个进程四步，计时汇总用各进程后 3 步。峰值显存取全部四步的最大值。

```bash
mkdir -p "$WORK/code" "$WORK/out"
git archive eae078a vlm_dflash scripts tests pyproject.toml | tar -xf - -C "$WORK/code"
gzip -dc raw/run.sh.gz >"$WORK/run.sh"
bash "$WORK/run.sh" "$WORK"
```

从本目录执行小型离线捕获的 warm-start 序列。脚本启动一次 Gloo 训练，随后用正常权重加载器载入保存的 FP32 权重，检查其中保留了无法用 BF16 表示的值。

```bash
python3 verify_warm_start.py
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --output /tmp/vela-sharded-bf16-summary.json
cmp summary.json /tmp/vela-sharded-bf16-summary.json
```
