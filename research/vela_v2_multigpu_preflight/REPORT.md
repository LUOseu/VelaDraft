# VelaDraft 多卡前置验证

## A800 视觉分片

在一张 A800-80GB PCIe 上，用 Qwen3-VL 的 H=32、HK=8、D=128 和 512 个查询行，比较相同输入的原 IEEE FP32 路径和 BF16 Tensor Core 路径。计时为 CUDA Event 三次测量中位数，范围为视觉段算子前向加反向。

| 视觉行数 | 可训练 K/V，FP32 → BF16 | 冻结 K/V，FP32 → BF16 |
|---|---:|---:|
| 32K | 169.62 → 29.25 ms | 140.66 → 6.56 ms |
| 64K | 339.04 → 60.27 ms | 280.50 → 13.24 ms |
| 128K | 687.69 → 120.67 ms | 569.15 → 26.55 ms |

SM80 的 D=128 采用前向 BM64/BN64/3 stages 和反向 BM32/BN32/1 stage。Softmax 统计、输出累加、合并状态和梯度归约保留 FP32。可训练 K/V 的梯度相对 L2 误差最高 0.319%，输出最高 0.159%。编译后的前向、反向均出现 `mma.sync...f32.bf16.bf16.f32`。以上为单卡算子证据，真实多卡扩展仍待 NCCL 实测。

两条 P0 Top-K 臂各在 A800 完成 4 次更新，消费 32 条相同的缓存参考。Projected 使用 atomic Routed VelaAttn，Borrowed 使用冻结视觉 K/V 反向。四 GPU 并发派发、设备隔离、跳过已完成臂和恢复未完成臂通过本地测试。实际节点只有一张卡。

## 32 样本竞品和原生终评

三套竞品真实训练器各完成 32 条参考和 4 次更新。DFlash-EDR 使用仓内训练器，Speculators 使用固定上游版本的训练器与冻结目标捕获，MMFlash 使用固定 SpecForge 版本与两遍 Visual-KL。MMFlash 对 32 张训练图使用同图长答再生变体，以满足两个监督块的输入条件，两遍共对齐 2,019 个参考 token。所有原生终评复用同一组 32 张 ChartQA 留出图。此开发配置中的训练阶段耗时仅作运行记录。

| 路径 | 训练 | vLLM 0.22.1 原生终评 |
|---|---|---|
| DFlash-EDR | 32 条，4 次更新 | 32/32 prompt 一致，17/32 贪婪输出一致 |
| SpecForge-MMFlash | 有图和无图各 32 条，4 次更新 | 32/32 prompt 一致，17/32 贪婪输出一致 |
| Speculators DFlash | 32 条 HF 目标捕获，4 次上游更新 | AR 完成，投机引擎初始化拒绝上游草稿的 M-RoPE |
| VelaDraft Full Projected | 32 条，4 次更新 | 32/32 prompt 一致，17/32 贪婪输出一致 |

完成 AR 与投机两路的三组评估使用同一引擎版本和原生采样配置。三组原生 AR 输出逐 token 相同。三组投机输出均在相同 15 条样本的相同首个位置偏离 AR。严格终评拒绝发布这些跑次的 AL 和加速比。安装版本所对应的 vLLM 文档要求 batch invariance 使用计算能力至少 9.0 的设备，当前 A800 为 SM80。SGLang 备用运行时启动前仍有缺失依赖。 [vLLM Batch Invariance 文档](https://docs.vllm.ai/en/v0.22.0/features/batch_invariance/)

## 正式数据资产

已保存真实 OCRBench 112 图、ChartQA 256 图、ALLaVA 112 图。三组共 480 张图，文件字节、模型读取 RGB 和校正 EXIF 后 RGB 分别去重，面板间均无交集。ALLaVA 来自固定的指令数据留出子集。 [完整面板清单](/Users/Admin/grounding-parallel/output/veladraft-v2-p0-assets/heldout/evaluation_manifest.json)

A800 的持久盘在本轮清点时仅余约 215 MiB，冻结教师权重与开发试验使用临时卷。正式 ≥10K 再生池和 32K/64K/128K 持久视频特征包还缺可验收输入，训练与留出之间的最终去重随真实训练集验收。

## 复现

```bash
python scripts/benchmark_visual_sharding_bf16.py --out "$OUT/sharding.json" --warmup 1 --repeats 3
python -m pytest -q tests/test_visual_sharded_attention.py tests/test_train_opd_borrowed_visual.py
python scripts/run_p0_borrowed_pair.py run-all --work "$P0" --devices 0 1 2 3 --evaluate
```

正式命令及源工件约定见 [干预计划](../../INTERVENTION_PLAN.md)。原始 JSON、训练日志和测试记录见 `raw/`。

本地测试 1,597 项通过、90 项跳过。A800 视觉分片与两条 Top-K 路径的最终专项 36 项通过、4 项跳过。
