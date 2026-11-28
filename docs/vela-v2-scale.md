# VelaDraft V2 扩大实验手册

V2 现在可用同一份 DFlash checkpoint 启动整步吞吐对照、EDR 到分支 TV 续训、视觉分片训练，以及投影 KV 与借用 KV 的 HF 贪婪评估。实验同时记录有效工作量、显存和质量。预计提速及相关性目标用于解释结果。

| 阶段 | 现有执行路径 | 扩大验证时的对照 |
|---|---|---|
| M0 | 动态锚点、锚点分组与 LPT、原地分块 CE、mmap、fused AdamW、Qwen3-VL 和 Qwen3.5 单遍探针 | 同有效批量扫描物理微批、CE 分块、worker；分别用 Speculators 原样强基线和项目原配置比较 |
| M1 | 精确或路由 VelaAttn、GQA 前向打包、KV owner 反向、视觉优先级 EDR、Qwen3-VL 树打分、Qwen3.5 dense/MoE 索引回放；DFLARE 的标量层融合与全词表训练配方沿用独立算法入口 | 同目标、相同视觉预算和数据划分，比较全量、均匀和 Top‑K；按实际累计 GPU 时间比较 CE、TV、EDR 与续训，单独追踪高视觉依赖首拒槽位 |
| M2 | HF 多轮借用视觉 KV、无私有视觉缓存行的提议、vLLM/SGLang 原生页视图、CUDA Graph 重放、可序列化视觉校准与验证预算、torchrun 视觉分片训练 | 原生 worker 的注册和页生命周期验证；H20/H200 的并发、尾延迟和容量测量；多卡 NCCL 的长视频分片及训练吞吐 |

[训练配置和入口](vela-training.md) · [原生 KV 绑定](serving-bridge.md) · [4090 实测](../research/vela_v2_scale_4090/REPORT.md)

## 训练资源分配

短样本更新的运行起点是 CUDA fused AdamW、mmap 特征和 CE 512。按原拟定的有效 batch 选择物理微批和梯度累积。每个对照使用同一初始权重、数据顺序和监督位置定义，并归档实际消费的样本与位置数。采集吞吐时把目标捕获、缓存生成和训练更新分别计时。端到端收敛曲线用三部分实际耗时之和作横轴。

```bash
vlm-dflash train --config "$CONFIG" --features "$FEATURES" \
  --set train.micro_batch_size=8 --set train.grad_accumulation_steps=8 \
  --set train.optimizer_fused=true --set train.offline_feature_mmap=true \
  --set drafter.anchor_layout=compact --set drafter.ce_backward=inplace --set drafter.ce_chunk_size=512
```

图文目标的多阶段续训接受明确的两个阶段步数。EDR 和 TV 的单位更新耗时不同，按时间预算的阶段比例从测量换算。初始化使用相同的发布 checkpoint，Stage 2 从 Stage 1 的权重重新启动优化器。 [两阶段入口](../scripts/train_vela_v2_stages.py)

```bash
python scripts/train_vela_v2_stages.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$INITIAL" --run-dir "$RUNS" --edr-steps "$STAGE1_STEPS" --tv-steps "$STAGE2_STEPS" \
  --edr-visual-priority 1 --set 'capture.visual_probe.layer_ids=[24,32]' \
  --set capture.visual_probe.query_chunk_size=64 --set capture.visual_probe.entropy_chunk_size=256
```

这条命令的层号适用于 Qwen3-VL-8B。Qwen3.5 以目标 `text_config.layer_types` 中的全注意力层号替换，并可显式指定 `--teacher-mode indexed`。原生线性注意力实现名称随运行摘要归档。需要复现参考面的随机采样行为时，同时保存样本顺序、预处理和生成协议。

DFLARE 层融合、全词表配方和可见域稀疏化应分别做消融。当前分支 TV 和视觉分片 launcher 的执行合同是固定锚点 DFlash。SwiGLU 等层编译、连续地址专用核、混合模型的无缓存回滚支持，需在对应配置的独立对照中测量。

## 服务资源分配

原生页适配模块接受实际 worker 的分配结果和当前请求行顺序。将计划的 DFlash checkpoint、target layer mapping、训练时视觉预算和中间候选范围绑定到部署版本。用实际引擎的 AR 输出逐 token 核对，记录抓取前后的数据指针、视觉行数、借用缓存容量以及 allocator 和调度器的真实页占用。覆盖 preemption、共享前缀、padding 行与请求重排后，再扫描 B1/8/16/32/64 及突发输入。

`VerificationCalibration.to_payload()` 和 `VerifierCostProfile.to_payload()` 保存训练集的逐槽生存率与计量身份。输入上一段已提交位置的视觉注意力质量、当前草稿首槽 margin 和实际带宽内能验证的候选数。H20 和 H200 分别实测每个 batch 和上下文桶的 verifier 时间，保存相同桶内可用的候选总数与耗时。宽度分配只用匹配的已测 profile。已有 HF 对照的成本来自批量 1，因此其延迟仅覆盖单请求。轻载树验证需要原生验证器支持，当前硬件校准 API 分配线性前缀。 [视觉校准 API](../vlm_dflash/serving/calibrated_verification.py) · [实测单请求预算](../research/vela_v2_continuation_4090/REPORT.md)

长视频先对每 rank 的原始视觉行、文本和整块 anchor 所有权做检查。跑通两 rank 的最小数据回放后，在同节点 NCCL 扫描 32K、64K、128K，记录设备、dtype、互连拓扑、传输计数、峰值与端到端更新时长。参考 launcher 以一个上下文组执行一个样本，设备数由 `torchrun` 设置。本文链接的单卡测试确认真实特征的训练通路，跨卡通信测量由多卡运行提供。 [视觉分片启动方式](vela-training.md#visual-context-parallel-training)

## 论文对照

Qwen3-VL-8B 用 ChartQA、OCR 和通用图文作为密集目标对照。在 Qwen3.5 dense 与 Qwen3.6 MoE 上分别建立同目标的重复评估，再加入 16K–40K 视频。比较 MMFlash 的视觉 KL 加权、Uni-LaSpec 的条件视觉选择、VisHead-Spec 的头路由与 V2 的同图多锚点执行。对服务报告吞吐、TPOT、P99 与最大持续并发。对训练报告实际有效位置、每轮接受 token、首拒槽位和达到同质量所需累计 GPU 时间。 [MMFlash](https://arxiv.org/abs/2611.18482) · [Uni-LaSpec](https://arxiv.org/abs/2611.01617) · [VisHead-Spec](https://arxiv.org/abs/2611.21839)
