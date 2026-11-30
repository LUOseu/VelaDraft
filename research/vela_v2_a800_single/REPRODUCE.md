# 复现单卡 A800 开发实测

代码入口位于提交 `5cb4477`。实测环境使用 NVIDIA A800 80GB PCIe、PyTorch 2.8.0+cu128、Triton 3.4.0 和 Transformers 5.12.1。目标模型来自官方 Qwen3-VL-8B-Instruct，修订号为 `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`。原始记录含目标和实验配置的指纹。分片编译问题修正前和修正后的回归日志分别保存在 `gpu-shard-and-teacher.*.gz` 与 `gpu-shard-fixed.*.gz`。

## 四臂训练与曲线

```bash
export CUDA_VISIBLE_DEVICES=0
export TRITON_CACHE_DIR="$EXECUTABLE_CACHE"
python scripts/smoke_p0_single_gpu.py --config "$CFG" --dataset-run "$PREPARED" \
  --work "$GPU_TEMP/p0-dev" --limit 4
```

`PREPARED` 指向 32 行训练、16 行候选留出的 prepared run。实测从 ChartQA 训练与留出分割及 TextVQA 开发资产选图，训练与留出以图像内容哈希核验。32 条再生参考随归档保存，图像继续引用节点的原始数据。`CFG` 需要指向本地完整目标权重。Triton 编译缓存需要置于允许执行共享库的卷，GPU 临时目录可单独放置权重、教师缓存和 checkpoint。

报告和曲线可通过归档重算。

```bash
cd research/vela_v2_a800_single
shasum -a 256 -c SHA256SUMS
python3 plot_p0.py
```

## 算子对照

测试命令与 GPU benchmark 参数保存在 `raw/validation/validate.sh.gz`。SGLang Top-256 路由复现脚本与独立样本读数在同一目录。将脚本中的工作目录替换为当前本地路径即可重放。

Exact 对照用到 Speculators v0.8.1 的 mask 和 FlexAttention wrapper，版本固定为 `a6578f87a5dd5587a2c620d61863aa54063fd47f`。benchmark 按所用两个文件的 SHA-256 核验，所有对照复用同一 K/V、锚点和上游梯度。 [Speculators 源码](https://github.com/vllm-project/speculators/tree/a6578f87a5dd5587a2c620d61863aa54063fd47f)

```bash
python scripts/run_visual_sharded_matrix.py --ranks 1 --out "$GPU_TEMP/matrix" \
  --anchors 32 --steps 2 --save-state-every 1 --fused-visual
```

GPU 验证的目标模型和开发 checkpoint 位于本次节点的临时卷。正式规模、计费与 2/8 rank 入口见 [干预计划](../../INTERVENTION_PLAN.md)。
