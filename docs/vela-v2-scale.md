# VelaDraft V2 扩大实验手册

V2 现在可用同一份 DFlash checkpoint 启动整步吞吐对照、EDR 到分支 TV 续训、视觉分片训练，以及投影 KV 与借用 KV 的 HF 贪婪评估。实验同时记录有效工作量、显存和质量。预计提速及相关性目标用于解释结果。

| 阶段 | 现有执行路径 | 扩大验证时的对照 |
|---|---|---|
| M0 | 动态锚点、锚点分组与 LPT、原地分块 CE、mmap、fused AdamW、Qwen3-VL 和 Qwen3.5 单遍探针 | 同有效批量扫描物理微批、CE 分块、worker；分别用 Speculators 原样强基线和项目原配置比较 |
| M1 | 精确或路由 VelaAttn、GQA 前向打包、连续地址快路径、KV owner 反向、视觉优先级 EDR、Qwen3-VL 树打分、Qwen3.5 dense/MoE 索引回放、DFlare 全词表 EDR/TV、DFlash2 条件 selector、DSpark 全词表 Markov 及置信度蒸馏 | 同目标、相同视觉预算和数据划分，比较全量、均匀和 Top‑K。按实际累计 GPU 时间比较 CE、TV、EDR 与续训，追踪高视觉依赖首拒槽位。 |
| M2 | HF 多轮借用视觉 KV、接受路径实时路由、树与线性模式选择、vLLM/SGLang opt-in worker、SGLang 借用草稿前向 CUDA Graph、torchrun 视觉分片和异步查询交换 | 原生进程的端到端等价、页生命周期、H20/H200 并发和容量，多卡 NCCL 长视频训练。 |

[训练配置和入口](vela-training.md) · [原生 KV 绑定与 worker](serving-bridge.md) · [4090 训练实测](../research/vela_v2_scale_4090/REPORT.md) · [vLLM 实测](../research/vela_v2_runtime_4090/REPORT.md) · [SGLang 实测](../research/vela_v2_sglang_4090/REPORT.md) · [原生长视频实测](../research/vela_v2_native_video_4090/REPORT.md)

## 训练资源分配

短样本更新的运行起点是 CUDA fused AdamW、mmap 特征和 CE 512。按原拟定的有效 batch 选择物理微批和梯度累积。每个对照使用同一初始权重、数据顺序和监督位置定义，并归档实际消费的样本与位置数。采集吞吐时把目标捕获、缓存生成和训练更新分别计时。端到端收敛曲线用三部分实际耗时之和作横轴。

短图的 8×2 PyTorch 对照可用 `train.compile_draft_layers=true` 和 `train.defer_step_metrics=true` 复现，稳态吞吐比同配置 eager 提高 12.6%。固定 8×8 且两臂均延后读取指标时，单独编译草稿层提高稳态吞吐 8.2%，峰值下降 0.84 GiB。选择编译时单独记录首次或复用缓存的启动成本。普通 trainer 读取 67,584 视频 token 时，FlexAttention 和精确 VelaAttn 的整步吞吐相差约 0.6%。 [4090 整步复测](../research/vela_v2_review_followup_4090/REPORT.md) · [8×8 编译对照](../research/vela_v2_review_followup_4090/compile64/REPORT.md)

有界 mmap 分片缓存可按 loader 进程启用。短图 8×8 的 16 分片对照中，训练主线程取数耗时下降 38.8%，同步整步吞吐变化为 +0.33%，进程峰值 RSS 上升。默认容量为一个分片，扩大时跟踪分片重用和峰值 RSS。 [分片缓存读数](../research/vela_v2_feature_shard_cache_4090/REPORT.md)

```bash
vlm-dflash train --config "$CONFIG" --features "$FEATURES" \
  --set train.micro_batch_size=8 --set train.grad_accumulation_steps=8 \
  --set train.optimizer_fused=true --set train.offline_feature_mmap=true \
  --set train.defer_step_metrics=true \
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

两阶段入口接受固定锚点 DFlare，保留层融合布局和目标采集层，并分别记录前向实际使用的融合概率与 FP32 master。固定预算对照可用 `--save-weights-only` 保留评估所需权重与训练日志，默认策略保存同一优化器的恢复状态。借用 KV 的续训和视觉分片 launcher 使用固定锚点 DFlash。CUDA FlexAttention 的 DFlash 可用 `train.compile_draft_layers=true` 复测动态层编译，编译计时和稳态分开。exact VelaAttn 可用 `drafter.vela_contiguous_context=true` 复测连续地址快路径，按视觉长度分别记录前向、掩码准备与前反向。混合模型原生回滚仍需对应验证。 [DFlare 复现](../research/vela_v2_dflare_4090/REPRODUCE.md) · [编译对照](../research/vela_v2_scale_4090/REPORT.md#草稿器层编译) · [连续地址实测](../research/vela_v2_scale_4090/REPORT.md#长视觉前缀与连续地址)

发布权重全量投影的留出 AL 为 2.653。投影与借用均保留前 128 个视觉位置时，AL 分别为 2.723 和 2.462。两臂都用 SDPA 时仍相差 0.250。借用路径的两种 TV 适配各有两个 24 秒同步更新时间短跑，本面板尚未看到恢复 AL 的证据。保留同位置对照、逐槽接受率以及与贪婪 AR 的逐 token 核对。 [等视觉预算对照](../research/vela_v2_borrowed_budget_4090/REPORT.md)

同预算层映射扫描评估含默认在内的 64 种映射，复选保留默认 `[1,17,33]`。最强替代 `[1,8,33]` 在留出短图上增加 0.012 token/轮，配对区间跨零。 [层映射校准与留出评估](../research/vela_v2_visual_layer_mapping_4090/REPORT.md)

Qwen3-VL 借用视觉 KV 的 TV 续训可用 `--borrowed-anchor-execution packed` 共享同一参考的文本投影。4090 的固定步数对照中，匹配同一参考、160 个锚点和 320 条教师分支的稳态整步吞吐提高 15.9%。同预算 16 图留出比较的接受长度差为 +0.034，配对区间跨零。 [打包训练与留出读数](../research/vela_v2_packed_borrowed_train_4090/REPORT.md)

在同一借用映射上，以 25 组逐层视觉 logit 偏置筛选和复选。复选保留零偏置。最强非零候选的留出 AL 为 2.450，零偏置为 2.462，两种借用均保有文本缓存几何及 AR 一致性。 [偏置、逐槽和算子耗时对照](../research/vela_v2_visual_logit_bias_4090/REPORT.md)

## 服务资源分配

原生页适配模块接受实际 worker 的分配结果和当前请求行顺序。两套固定版本入口、checkpoint 准备和受支持的数据路径见引擎手册。将 DFlash checkpoint、target layer mapping、训练时视觉预算和候选范围绑定到部署版本。用实际引擎的 AR 输出逐 token 核对，记录数据指针、视觉行数、缓存容量以及 native allocator 和调度器的真实页占用。先检查 preemption、padding 行和请求重排，再扫描 B1/8/16/32/64 及突发输入。共享前缀、PD 分离和混合模型 native worker 仍为单独交付项。 [引擎手册](serving-bridge.md)

`VerificationCalibration.to_payload()` 和 `VerifierCostProfile.to_payload()` 保存训练集的逐槽生存率与计量身份。输入上一段已提交位置的视觉注意力质量、当前草稿首槽 margin 和实际带宽内能验证的候选数。H20 和 H200 分别实测每个 batch 和上下文桶的 verifier 时间，保存相同桶内可用的候选总数与耗时。宽度分配只用匹配的已测 profile。已有 HF 对照的成本来自批量 1，因此其延迟仅覆盖单请求。 [视觉校准 API](../vlm_dflash/serving/calibrated_verification.py) · [实测单请求预算](../research/vela_v2_continuation_4090/REPORT.md)

MM-D-cut 的 `select_verification_mode` 比较预计提交 token 数与实测验证时间的比值。树候选使用 `TreeVerificationProfile`，按硬件、批量、上下文桶、目标深度和树形状保存独立生存率及耗时。预算按锚点之外的物理候选行计数。批量为 1 且树的预计速率更高时选择树。多请求和证据不足的上下文桶沿用匹配的线性分配。HF DFlash 的 `verification_mode_policy(request, prefix_length, hardware)` 回调用前缀长度定位上下文桶，提供相应的 profile 并返回模式选择。每轮统计记录实际执行的模式和计量身份。 [模式选择 API](../vlm_dflash/serving/calibrated_verification.py)

轻载 HF 贪婪解码可在 `spec_generate` 传入 `ProposalTreeConfig(max_nodes=12, branch_factor=2)`。Qwen3-VL 全注意力目标在一次 eager 或 SDPA 前向中按祖先掩码验证 DFlash 或 DFlash2 候选。`max_nodes` 包含已知锚点。每个节点的绝对位置和 MRoPE 坐标随树深度递增，提交时按接受路径整理 KV。同时传入 `visual_round_config` 时，从刚提交的查询及其可见祖先读取视觉注意力。DFlash 可用该信号选择下一轮借用的视觉行。 [提议树预算](../vlm_dflash/serving/proposal_tree.py) · [视觉读出](../vlm_dflash/serving/visual_round.py)

下面的 Qwen3-VL-8B 单卡测试比较原生 AR、线性验证、逐 token 树验证和打包树验证。`--strict-margin` 根据目标前两名 logits 差值启发式触发当前轮回退。对逐 token 一致性有硬要求的请求使用 `sequential_target_verification=True`。输出保存每次实际目标前向的行数、时间、接受的分叉节点以及逐 token 一致性，任一模式与 AR 输出不一致会返回非零状态。排查差异时单独加 `--capture-decision-trace` 记录每个决策的前五个 logits。 [测速入口](../scripts/benchmark_proposal_tree.py)

```bash
python scripts/benchmark_proposal_tree.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$CHECKPOINT" --output "$RUNS/vela-proposal-tree-qwen3vl8b.json" \
  --device cuda:0 --max-nodes 12 --branch-factor 2 --strict-margin 0.25 \
  --limit 4 --new-tokens 32 --warmup 1 --repeats 3 --set target.attn_implementation=sdpa
```

追加 `--visual-layers 24 32 --visual-top-k 32` 可测量 Qwen3-VL-8B 的在线视觉读出。DFlash 的 `--borrowed-visual-layers` 按草稿层顺序为每层指定一个目标 KV 层，三层草稿可用 `--borrowed-visual-layers 8 16 24` 做烟测。

收集模式校准数据时追加 `--split data --capture-calibration`，并按配置分别采集线性与树验证轮次。每轮记录前缀长度、目标前向耗时、实际候选深度、裁剪后的供给宽度和接受路径长度。使用单独数据拟合后，在 `val` 分割做逐 token 核对与端到端测速。

实时线性预算用 `scripts/benchmark_adaptive_verification.py --live-visual-rounds`。对完整请求成本的对照增加 `--profile-include-round-overhead`，用图像隔离的校准集计入每轮草稿、视觉读出和调度开销。真实 8B 模型的固定和自适应四臂在严格逐步验证下各有 16/16 等价。 [运行时读数](../research/vela_v2_runtime_4090/REPORT.md)

原生 Qwen3-VL 视频先用 `scripts/sample_video_frames.py` 保留实际帧时间戳，再用 `scripts/capture_video_features.py` 写入带视频 token ID 和三轴 MRoPE 的离线 FeatureStore。取特征时默认按需保留目标层，可用 `--hidden-capture all` 跑 HF 全层对照。单卡 NCCL 已用原生视频完成 16,896、33,792、67,584 和 135,168 位置的训练更新。128K 捕获采用视觉 RoPE 行分块与 CUDA expandable segments。HF 服务入口可对照全量投影、固定 stride 和同视觉预算的实时 Top‑K 借用。 [4090 视频实测](../research/vela_v2_video_4090/REPORT.md) · [长视频按需捕获](../research/vela_v2_long_capture_4090/REPORT.md)

多卡试验先检查每 rank 的视觉行、文本和整块 anchor 所有权，再在同节点 NCCL 扫描 32K、64K、128K，记录 dtype、互连拓扑、传输计数、峰值与端到端更新时长。参考 launcher 用 `--context-parallel-size` 调整每条序列的 rank 数，其余 rank 可组成处理不同参考的上下文组。 [视觉分片启动方式](vela-training.md#visual-context-parallel-training)

原生 vLLM 负载入口为 `scripts/benchmark_native_visual_vllm_load.py`。用同一组请求与到达种子独立启动 AR、标准投影和借用三个进程。闭环扫 B1/8/16/32/64，开环输入支持泊松流和周期突发，结果包含请求的输出 token 时间戳、首次实际调度、显存页、抢占和完成状态。 [负载入口](../scripts/benchmark_native_visual_vllm_load.py)

## 论文对照

Qwen3-VL-8B 用 ChartQA、OCR 和通用图文作为密集目标对照。在 Qwen3.5 dense 与 Qwen3.6 MoE 上分别建立同目标的重复评估，再加入 16K–40K 视频。比较 MMFlash 的视觉 KL 加权、Uni-LaSpec 的条件视觉选择、VisHead-Spec 的头路由与 V2 的同图多锚点执行。对服务报告吞吐、TPOT、P99 与最大持续并发。对训练报告实际有效位置、每轮接受 token、首拒槽位和达到同质量所需累计 GPU 时间。 [MMFlash](https://arxiv.org/abs/2611.18482) · [Uni-LaSpec](https://arxiv.org/abs/2611.01617) · [VisHead-Spec](https://arxiv.org/abs/2611.21839)

逐槽入口 `scripts/diagnose_slot_oracle.py` 接受多个 `--checkpoint 阶段=路径`，在同一锚点分别报告教师前缀与草稿前缀的全词表 `1−TV`、trunk Top‑K 和严格串行贪婪 MAL。DFlash2 另报真实 Top‑K selector 重叠及目标在候选集合上的概率质量。DSpark 报告 Markov 重叠与置信度并计入其第八槽。`scripts/prepare_slot_oracle_panels.py` 可复建两组 16 图的 OCRBench 和 ALLaVA 面板。`scripts/benchmark_sampling.py` 按图和种子配对比较 T=0 与 T=1 输出，支持外部面板和 OCRBench v1 参考评分。 [外部逐槽与采样复现](../research/vela_v2_external_4090/REPRODUCE.md) · [DFlash2 同源续训](../research/vela_v2_dflash2_4090/REPORT.md) · [DSpark 同源续训](../research/vela_v2_dspark_4090/REPRODUCE.md)

同一 Qwen3-VL-8B 目标上，以各草稿器自己采样的相同路径比较缓存串行和树打分。含预填充的教师阶段提速分别为 DFlash 5.36×、DFlash2 6.01×、DSpark 5.85–5.92×、DFlare 5.93–5.98×。DFlash 用 16 图，其余用 8 图，DSpark 保持原生八槽。数值检查与训练接受长度随各自原始记录归档。 [DFlash](../research/vela_v2_continuation_4090/REPORT.md#共享图文前缀与混合状态回放) · [DFlash2](../research/vela_v2_dflash2_4090/REPORT.md#共享视觉前缀与树打分) · [DSpark](../research/vela_v2_dspark_4090/REPORT.md#共享视觉前缀与树打分) · [DFlare](../research/vela_v2_dflare_4090/REPORT.md#共享图文前缀)

原生视频的教师对照覆盖 SA-V 和 Video-MME 的 16,896、33,792 视觉 token。同提议的树式后缀打分分别提速 7.32×、7.42×，计入视觉及文本预填充和全词表投影后，教师总时长分别下降 12.0%、9.2%。扩大验证时把教师预填充、分支打分、草稿更新及留出集评估分开记录。 [原生视频共享教师](../research/vela_v2_video_teacher_4090/REPORT.md)

Qwen3-VL 投影续训可用 `--teacher-hidden-capture selected` 压低教师预填充显存。4090 上两段 32K 视频的峰值由约 45.1 降至 29.0 GiB，审计输出的哈希逐项一致。单次 64K 容量对照的全层模式 OOM，按需模式完成树式教师打分，预填充峰值为 40.50 GiB。 [按需教师](../research/vela_v2_selected_teacher_4090/REPORT.md)

`train-opd --video-panel` 已用 67,584 视觉 token 的原生视频完成两步真实 AdamW 更新。冻结教师增加 8,192 行 MLP 分块后，第二步从 OOM 变为完成，整步峰值为 45.09 GiB。同一视频的 32K 版本完成两步的时间由缓存串行的 21.83 秒降至树式的 20.21 秒。 [原生视频续训](../research/vela_v2_native_opd_4090/REPORT.md)

原生视频留出试验用了三段与训练原片隔离的视频。32K 串行和树式在同一 27 秒预算下各完成三步，实际更新耗时为 32.34/30.04 秒，平均输出 token/轮为 2.182/2.133。发布权重为 2.133，64K 两步为 2.087。四臂合计 384/384 个贪婪输出 token 一致。扩大实验时分别记录预算超出、首槽机会及接受率。 [留出接受长度](../research/vela_v2_native_opd_holdout_4090/REPORT.md)

重复访问原生视频时，可用 `--teacher-prefill-cache-mib` 将冻结教师的预填充状态保留在有界主机缓存。16K/32K 混合四步的总时间由 28.63 秒降至 22.07 秒，64K 两步由 48.51 秒降至 34.78 秒，各组最终参数逐张量一致。按训练集复用率与节点主机内存选择容量。 [主机缓存对照](../research/vela_v2_teacher_prefill_cache_4090/REPORT.md)

同一 16K/32K 面板缩到 6,200 MiB 预算时，普通 LRU 四步零命中、三次淘汰，耗时 39.07 秒。前瞻写入策略用 2.94 GiB 实际主机缓存获得一次命中，完成四步用 27.05 秒，关闭缓存为 29.11 秒。 [受限缓存写入对照](../research/vela_v2_teacher_prefill_admission_4090/REPORT.md)

在四段真实原生视频、三轮共 12 步的同顺序对照下，9,200 MiB 的前瞻策略将更新时间从普通 LRU 的 71.43 秒降至 57.61 秒，关闭缓存为 69.14 秒。三臂的最终参数逐张量一致。缓存日志现在提供逐参考的驻留和淘汰，可在长任务恢复后按已提交日志复算。 [四视频缓存对照](../research/vela_v2_teacher_prefill_multiclip_4090/REPORT.md)

## 路线图验收状态

| 验证组 | 现有证据 | 完整验收所需证据 |
|---|---|---|
| Roofline 与训练强基线 | 4090 已覆盖 512、1K、4K、8K、16K 视觉长度的 exact 和 Top‑256 延迟、显存及 Speculators v0.8.1 对照，真实 Qwen3-VL-8B 有等有效批量训练记录 | 取得带 Nsight Compute 计数器权限的机器，补同五个长度的实际 DRAM 字节与有效 Tensor Core 利用率 |
| Time-to-Quality 与两级控制变量 | 4090 已有 TV、EDR、MMFlash 图像损失和三种子 48 秒多保真续训。两级校正对全量的 Q4 接受率差值为 +2.0 个百分点，配对区间跨零。合并低保真反向在种子 42 等时增加 21.2% 更新，已单独记录接受行为。 [多种子复测](../research/vela_v2_control_repeats_4090/REPORT.md) | 扩大独立留出面板和训练规模，计量共同再生及完整训练流水线，复测 Qwen3.5-9B 官方和长视频配方 |
| 逐槽 Oracle | ALLaVA 和 OCRBench 各 16 图已有 DFlash、DFlash2、DSpark 与 DFlare 两阶段，后三种均有同父权重等时离策略对照，保留真实提议分布重叠和严格 HF 贪婪 MAL | 扩大面板、种子和目标主干，补各 drafter 的匹配原生引擎 MAL |
| H20/H200 推理 Pareto | 4090 已有 vLLM 与 SGLang 的 AR、投影和借用三臂，并发 1/8/16/32/64、泊松和突发到达，以及缓存容量和逐 token 差异。vLLM 还实测了 head 与 ragged 主干批处理 | 两硬件的实际 runtime profile、可持续接纳容量及 CUDA Graph 生产模式 |
| 原生借用草稿 CUDA Graph | SGLang 4090 在真实图像并发 1/8/16 和 37,632 视频 token 双请求执行了借用草稿的完整前向重放，记录实际批型命中和显存 | 更大并发的捕获预算、设备迁移以及 vLLM 和混合主干的接线 |
| 原生长视频视觉路由 | SGLang 4090 用相同 1/32 草稿行预算比较固定 stride 和最后已提交查询选位。实时路由已接通原生目标 CUDA Graph。页上批量打分在 37,632 视频 token 双请求选位快 2.39×，真实图像并发 32 吞吐提高 11.7% | 更多视频和多轮任务，补 H20/H200 路由核与高并发扫描，以及跨引擎验证 |
| 逐请求原生验证预算 | SGLang 4090 的 eager FlashInfer 已接入实测成本与实时特征。图感知 Triton 分配器在短图并发 4/8 比校准 eager 吞吐高 6.1%/3.8%，完整宽度吞吐最高。18,816 和 37,632 视频 token 上已实测冷图、热图和 eager 成本。留出长视频未触发图捕获，较长桶用紧凑 eager 少验 32 行。18,816 桶的冷缓存快路径跳过 53/53 次预算特征采集，保持逐 token 输出一致。 [图感知预算](../research/vela_v2_sglang_graph_budget_4090/REPORT.md) · [长视频校准与快路径](../research/vela_v2_sglang_video_graph_budget_4090/REPORT.md) | 混合长度、长输出和高并发画像、跨硬件和跨引擎的结果一致性 |
| 原生视频推理与问答 | SGLang 4090 用原始 MP4 完成 18,816 和 37,632 视频 token 的对照。确定性 eager 静态与学习宽度相对全宽控制分别减少 35.3% 和 27.1% 目标行。静态与学习型的确定性精确图分别在并发 2 执行 38 和 39 批，零填充。各组均有 4/4 请求与确定性 AR 逐 token 一致。 [静态宽度](../research/vela_v2_sglang_ragged_decode_replay_4090/REPORT.md) · [学习宽度](../research/vela_v2_sglang_replay_policy_4090/REPORT.md) · [图感知学习宽度](../research/vela_v2_sglang_replay_graph_policy_4090/REPORT.md) | 扩大校准与留出视频、并发和长输出对照，按 GPU 重测成本、冷暖开销与捕获摊销期 |
| 原生视频视觉分片 | 已实测原生 MRoPE、单卡 NCCL 135,168 行更新、双 Gloo 数据组各读取一段真实 33,792 行视频，以及 8 rank Gloo 的两个上下文组合成 32K–128K 更新。四 rank 已对照稠密 loss、梯度与 AdamW。 [训练分组与实测](../research/vela_v2_training_mesh_4090/REPORT.md) | 真视频 8 卡 32K–128K 的 NCCL 组、链路字节、显存和端到端结果 |
| 参数梯度通信 | 视觉分片训练支持显式分桶。发布 DFlash 的 2.34 GiB FP32 梯度在四 rank Gloo 以 128 MiB 分桶将调用从 36 降到 18，提交字节一致。真实 128K 单卡视频已验证 CUDA 打包与 NCCL 路径，四 rank 已对照稠密 AdamW 更新。 [参数归约复测](../research/vela_v2_gradient_buckets_4090/REPORT.md) | 真多卡 NCCL 跨拓扑的峰值、实际链路字节和整步收益 |
| 视觉分片混合精度 | 真实 135,168 行单卡视频用 BF16 计算、FP32 梯度归约和 master，匹配整步中位数 7.317 到 3.536 s、峰值 43.11 到 30.99 GiB。双 Gloo 真实数据组完成两步常驻 AdamW，warm-start 已验证保留 FP32 权重。 [混合精度实测](../research/vela_v2_sharded_bf16_4090/REPORT.md) | 真多卡 NCCL 混合精度下的持续训练、链路与长程数值 |
| 视觉特征缓冲与混合长度 | 真实 128K 上，省去拼接后 BF16 整步峰值 30.99 到 27.77 GiB。单卡 32K/128K 交替时，回到短样本的峰值为 16.09 GiB。双 Gloo 32K/64K 集中筛选将另一 rank 的分片加载从 2 降到 1。双 Gloo 16K/32K 长度分组将归约到达差从 4.16 降至 0.88 s，整步吞吐提高 5.8%。 [缓冲对照](../research/vela_v2_packed_visual_4090/REPORT.md) · [集中筛选](../research/vela_v2_mixed_video_4090/REPORT.md) · [长度分组](../research/vela_v2_length_buckets_gloo/REPORT.md) | 多 GPU 混合批量的 I/O、归约等待、整步收益及等时学习质量 |
| 视觉分片训练状态恢复 | 恢复状态含 FP32 master、AdamW、各 rank 数据游标与 RNG。两 rank 捕获数据已验证数据分组和跳样下的精确续训。单卡 CUDA 在写入中退出后从已提交状态恢复，最终张量与连续训练逐字节一致。 [故障注入与归档](../research/vela_v2_sharded_resume_4090/REPORT.md) | 发布权重在多 GPU 上的实际 checkpoint 开销和长程恢复 |
| 精确性和组件消融 | HF 严格串行五种子在原面板各 80/80 一致，OCRBench 子集三种子各 48/48 一致并有作者评分。SGLang 4090 已接入正式 worker 的确定性重放，覆盖全宽、紧凑和精确行数目标图。按请求余量定价的短窗口与确定性 AR 一致 256/256 token，两个固定长输出重放臂各一致 512/512 token。 [固定前缀探针](../research/vela_v2_sglang_verify_decode_probe_4090/REPORT.md) · [正式 worker 重放](../research/vela_v2_sglang_production_decode_replay_4090/REPORT.md) · [长输出验证](../research/vela_v2_sglang_capture_horizon_4090/REPORT.md) | 扩大视频、请求并发、设备和引擎，再补 Qwen3.5-9B、Qwen3.6-35B-A3B、完整任务打分及四 drafter 的端到端七模块消融 |

开发期以可复算的模块读数推进。路线图中的性能目标随各自对照记录，逐 token、梯度与缓存所有权用各自的正确性检查报告。

[等时续训及控制实测](../research/vela_v2_time_frontier_4090/REPORT.md) · [DSpark 训练与教师复测](../research/vela_v2_dspark_4090/REPORT.md) · [DFlare 同源对照与真实续跑](../research/vela_v2_dflare_4090/REPORT.md) · [原生并发和主干批处理](../research/vela_v2_runtime_4090/REPORT.md)

[SGLang 原生借用草稿 CUDA Graph](../research/vela_v2_sglang_proposal_graph_4090/REPORT.md) · [SGLang 原生视觉路由](../research/vela_v2_sglang_visual_route_4090/REPORT.md) · [实时路由的目标与草稿图](../research/vela_v2_sglang_target_route_graph_4090/REPORT.md) · [原生页上视觉打分](../research/vela_v2_sglang_paged_route_4090/REPORT.md)

[原生逐请求紧凑验证](../research/vela_v2_sglang_compact_verify_4090/REPORT.md) · [紧凑目标图](../research/vela_v2_sglang_compact_graph_4090/REPORT.md) · [原生校准预算](../research/vela_v2_sglang_calibrated_budget_4090/REPORT.md) · [长视频校准预算](../research/vela_v2_sglang_video_budget_4090/REPORT.md)
