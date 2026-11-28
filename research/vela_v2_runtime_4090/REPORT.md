# VelaDraft V2 运行时续建与单卡读数

这轮接通了贪婪提议树、按提交路径读实时视觉注意力的路由，以及用独立校准数据在树形和线性宽度间选型的接口。仓库提供适用于 vLLM 0.22.1 和 SGLang 0.5.23 的显式启用外部 worker。训练侧扩展到 DFlare 的视觉 EDR 与分支 TV，视觉分片的查询交换开始与本地计算交叠。

## Qwen3-VL-8B 轻载树

RTX 4090 使用同一公开 DFlash 权重和 16 张留出图，每次生成 32 个 token。每组两次测量。打包树的最大物理行数为 12，分支因子为 2。0.25 margin 对照记录全部输出，包括并行执行观察到的分歧。目标 forward 数包含预填充和回退。

| 执行方式 | 与 HF target-only AR 一致 | 总目标 forward | 逐次 wall 中位数 | 接受的非主干候选 |
|---|---:|---:|---:|---:|
| AR | 32 / 32 | 1,024 | 0.706 s | 0 |
| 线性并行校验，带回退 | 26 / 32 | 482 | 0.442 s | 0 |
| 逐步树 | 32 / 32 | 1,044 | 0.776 s | 98 |
| 打包树，带回退 | 30 / 32 | 446 | 0.431 s | 90 |

两个打包分歧来自同一张图的两次运行，首次差异是第 15 个 token，在接受相同主干之后发出的 bonus。打包前向的 margin 只能作实验启发式。另一次带按轮视觉观测、margin 1.0 的同图运行中，逐步树 16/16 等价，打包树 15/16。严格逐 token 对照采用逐步验证。8 张独立训练侧图片的 profile 运行记录了每轮候选深度、视觉质量、目标前向次数和耗时，提供同硬件树结构校准的原始数据。[首次树对照](raw/qwen3vl8b_tree16.json.gz) · [树视觉观测](raw/qwen3vl8b_tree_visual16.json.gz) · [校准面板](raw/qwen3vl8b_tree_calibration.json.gz)

## 实时视觉路由与轮成本

同一 8B 目标对 8 张训练侧图片校准，留出 16 张不同图像。实时路由用已提交的目标 query 与其可见 K 做 Top‑32 选择，借用目标层 `[1,17,33]` 的视觉 KV。四臂都使用严格逐步目标校验。第一组 profile 计验证目标时间，第二组在相同配置中还计入从校准轮数摊销得到的 **10.82 ms 非目标开销**。四臂在两轮中均为 16/16 与目标逐 token 一致。

| 成本与执行方式 | 提议位置数 | 验证轮数 | 目标 forward | 单图 wall 中位数 |
|---|---:|---:|---:|---:|
| 轮成本实验，普通投影全量 | 1,158 | 193 | 539 | 0.811 s |
| 轮成本实验，固定 Top‑32 借用 | 1,235 | 205 | 538 | 0.836 s |
| 轮成本实验，实时 Top‑32 借用 | 1,241 | 207 | 540 | 0.842 s |
| 只计目标验证，自适应实时借用 | 718 | 286 | 528 | 1.278 s |
| 加每轮开销，自适应实时借用 | 749 | 271 | 528 | 0.872 s |

实时选位在这个小面板的贪婪接受与固定同预算借用相近。缩短预算减少提议位置，但会增加轮数。含轮成本的运行少 15 轮。两次独立运行的系统开销不同，墙钟差需通过同进程配对来估计。两个 profile 用首轮各固定宽度的真实验证耗时和初始 prompt 长度桶，部署侧不同并发的调度成本需要分别标定。[验证时间 profile](raw/qwen3vl8b_adaptive_live.json.gz) · [含轮成本 profile](raw/qwen3vl8b_adaptive_live_round_cost.json.gz)

同进程配对复测固定了校准数据和实测目标成本，先预热一次，每图交替执行五臂并测量两次。只计目标与计入轮开销的自适应两臂在 32 次运行中均完全等价。计入轮开销后，验证轮数 **572 → 542**，候选位置 **1,436 → 1,498**，目标 forward 保持 1,056 次。单次 wall 中位数 **0.871 → 0.866 s**。配对总墙钟比为 **0.9920**，按图重采样的 95% 区间为 [0.9880, 0.9954]。同一运行的固定实时路由中位数为 0.835 s。这个配对区分了宽度策略的边际效应与前两次独立运行的时间波动。 [配对原始记录](raw/qwen3vl8b_adaptive_paired_cost.json.gz)

在小型真实 Qwen3-VL CPU 模型上，三个校准 prompt 的独立线性和树 profile 驱动一个不同测试 prompt。选到 5 次打包树和 8 次线性宽度 0，14 次目标 forward，生成 16 个 token 与 AR 相同。硬件与 batch 或上下文桶不匹配时，树候选不参与该次选择。大批量的线性宽度仍由已测成本表分配。[CPU 选型实测](raw/mode_switch_cpu.json.gz)

## 原生 vLLM 单卡对照

在同一张 RTX 4090 上运行 vLLM 0.22.1，使用 PyTorch 2.11.0+cu130、BF16、FLASH_ATTN、eager、原生 PyTorch sampler 和关闭前缀缓存的同步调度。AR、投影、借用用同一组 4 张图，各生成 32 个贪婪 token，最大同时调度 2 个请求，三臂各做一轮预热。归档逐 token 输出、worker 计数、已分配 KV block 数及日志。 [AR](raw/vllm_ar4.json.gz) · [投影](raw/vllm_projected4.json.gz) · [借用](raw/vllm_borrowed4.json.gz)

| 原生路径 | 与 AR 一致的请求 | token/s | 原生验证轮数 | 草稿私有视觉行峰值 | 目标 KV blocks |
|---|---:|---:|---:|---:|---:|
| AR | 4/4 | 91.0 | — | — | 5,090 |
| DFlash 投影 | 4/4 | 142.8 | 46 | 521 | 4,505 |
| DFlash 借用 | 3/4 | 128.6 | 49 | 0 | 4,505 |

投影与借用使用同一公开 DFlash checkpoint，原生计数中每轮接受草稿 token 分别为 1.696 和 1.531，不含 bonus。借用的首次分歧是 `coco-train-203564` 的输出索引 15，AR 为 448，借用为 16445。保留该分歧作为回归输入。视觉行是提议边界 worker 观察值，KV blocks 是引擎为当前配置分配的块数。吞吐仅覆盖一次小规模批量调用。 [原生逐 token 汇总](summary.json)

独立流式调用用同一组图片和固定请求顺序，以 `AsyncLLM` 各测 4 个并发 1 请求和 4 个并发 2 请求。这两种负载下，三臂各完成 4 个请求，均有实际调度观测。投影和借用各在两个并发点达到 4/4 逐 token 匹配。批量调用的分歧仍保留。 [流式 AR](raw/vllm_load_ar4.json.gz) · [流式投影](raw/vllm_load_projected4.json.gz) · [流式借用](raw/vllm_load_borrowed4.json.gz)

| 原生路径 | 并发 1 token/s | 并发 2 token/s | 并发 2 TTFT P99 ms | 并发 2 TPOT P99 ms |
|---|---:|---:|---:|---:|
| AR | 50.2 | 91.9 | 111.9 | 20.6 |
| DFlash 投影 | 89.2 | 138.0 | 128.8 | 13.9 |
| DFlash 借用 | 80.0 | 121.6 | 130.4 | 14.4 |

每个流式窗口的 P99 只由 4 个请求计算，用于核对计量入口。长期负载和目标接纳容量需要更大的并发与样本。 [并发汇总](summary.json)

### 并发与到达流扫描

使用同一目标、同一 16 图面板及种子。每臂每种负载发出 64 个请求，每张图重复 4 次，最多生成 32 个 token。三臂各完成全部请求。时延、实际调度与请求状态逐条保存。 [三臂原始结果](raw/vllm_load_sweep_ar.json.gz) · [投影](raw/vllm_load_sweep_projected.json.gz) · [借用](raw/vllm_load_sweep_borrowed.json.gz)

| 负载 | AR token/s | 投影 token/s | 借用 token/s | 投影与 AR 一致 | 借用与 AR 一致 |
|---|---:|---:|---:|---:|---:|
| 并发 1 | 49.4 | 84.6 | 77.5 | 48/64 | 48/64 |
| 并发 8 | 272.2 | 236.2 | 211.7 | 38/64 | 42/64 |
| 并发 16 | 425.3 | 268.4 | 234.9 | 39/64 | 29/64 |
| 并发 32 | 570.4 | 278.5 | 256.2 | 37/64 | 35/64 |
| 并发 64 | 698.5 | 288.2 | 259.5 | 38/64 | 47/64 |
| 泊松 8 请求/s | 264.1 | 256.9 | 235.7 | 44/64 | 37/64 |
| 每秒突发 32 | 692.5 | 286.1 | 254.8 | 32/64 | 33/64 |

并发 64 时三臂调度器均报告最多 64 个运行请求，TTFT P99 分别为 2,138、2,772 和 2,827 ms，TPOT P99 分别为 79.8、208.0 和 232.7 ms。引擎实际分配目标 KV 块 4,515、3,738 和 3,738，峰值已用比例分别为 25.8%、31.2% 和 31.5%。借用在所有提议边界的草稿私有视觉行仍为 0，投影峰值为 15,096。并发 64 是本次负载上限。两种草稿在高并发均慢于 AR，且较大样本暴露了两条原生草稿路径的 token 分歧。 [复算汇总](summary.json)

### 首次分歧回放

对 4 图批量面板进行了三次计时重复，然后分别批量和逐请求提交以收集原生输出 logprobs。回放发生在计时和 worker 统计读取之后。投影三个窗口各 4/4 一致，发布权重借用各 3/4 一致。用同一层配对和 128 视觉行预算适配 64 步后的借用权重各 4/4 一致。每轮接受草稿 token 分别为 1.696、1.531 和 1.340。适配读数来自这 4 图与同一个权重快照。 [投影回放](raw/vllm_replay_projected.json.gz) · [借用回放](raw/vllm_replay_borrowed.json.gz) · [适配回放](raw/vllm_replay_adapted.json.gz)

在同一 prompt token 数组和相同 15-token 生成前缀下，AR 与投影在索引 15 的两个最高 logprob 相同，输出 448。发布权重借用的批量回放中，16445 比 448 高 0.25 nats，输出 16445。逐请求提交时借用在该位置也输出 448，两个候选的记录分数再次相同。分歧随本次请求编组及权重变化，较大并发下的路径等价仍需验证。 [AR 回放](raw/vllm_replay_ar.json.gz) · [逐位置分数](summary.json)

同一个 4 图面板用 vLLM 的 `VLLM_BATCH_INVARIANT=1` 在 eager 模式下重跑。借用两个计时窗口均为 4/4 与 AR 一致。两种提交方式在已知分歧位置均输出 448，且 AR 和借用的两个候选分数逐项相同，间隔为 0.25 nats。两个计时窗口的 AR 用时约 2.81 s，借用约 1.79 s。 [vLLM 0.22.1 批量不变性](https://docs.vllm.ai/en/v0.22.1/features/batch_invariance/) · [控制开关](raw/vllm_invariant_replay_controls.json.gz) · [AR](raw/vllm_invariant_replay_ar.json.gz) · [借用](raw/vllm_invariant_replay_borrowed.json.gz)

### 草稿 LM head 批处理

固定权重、图片顺序、采样和调度设置，分别在投影、借用条件下比较每次为一个请求打分和每次最多为 16 个请求打分。每个并发点发出 64 个请求，全部完成。张量按请求顺序拼接，裁剪和草稿私有缓存按请求更新。 [配对汇总](summary.json)

| 并发 64 | 单请求打分 token/s | 批量打分 token/s | head 调用次数变化 | 目标 KV blocks 变化 | 批量与单请求输出一致 |
|---|---:|---:|---:|---:|---:|
| 投影 | 289.8 | 336.7 | 803 → 58 | 3,738 → 3,678 | 47/64 |
| 借用 | 260.4 | 308.2 | 887 → 61 | 3,738 → 3,678 | 41/64 |

批处理使并发 64 的投影和借用吞吐分别增加 16.2% 和 18.4%，记录到单次最多评分 112 行。两组仍保留模块开启后的实际 token 分歧。借用在两个并发点的草稿私有视觉行峰值均为 0。目标块数变化包含引擎为批量 logits 暂存留出的显存。 [投影基线](raw/vllm_head_batch_projected-1.json.gz) · [投影批处理](raw/vllm_head_batch_projected-16.json.gz) · [借用基线](raw/vllm_head_batch_borrowed-1.json.gz) · [借用批处理](raw/vllm_head_batch_borrowed-16.json.gz) · [CUDA 回归](raw/vllm_head_batch_cuda.xml.gz)

### 并发 64 的批量不变性对照

同一 16 图面板、每图四次请求和相同 eager 设置，三臂均启用 `VLLM_BATCH_INVARIANT=1`，两条草稿路径用 head 批大小 16。三臂各有 64 个请求完成。借用草稿在提议边界的私有视觉行峰值仍为 0。 [实际开关](raw/vllm_invariant_load_controls.json.gz) · [AR](raw/vllm_invariant_load_ar64.json.gz) · [投影](raw/vllm_invariant_load_projected64.json.gz) · [借用](raw/vllm_invariant_load_borrowed64.json.gz)

| 路径 | 与本组 AR 一致 | token/s | TPOT P99 ms | 目标 KV blocks |
|---|---:|---:|---:|---:|
| AR | 64/64 | 562.2 | 96.6 | 4,722 |
| 投影 | 60/64 | 238.5 | 249.7 | 3,689 |
| 借用 | 60/64 | 214.2 | 282.7 | 3,689 |

两条草稿路径的剩余分歧均出现在 `coco-train-232223` 的索引 7 或 `coco-train-459912` 的索引 28。小面板上的批量不变性修复覆盖了已知单条分歧，并发 64 的记录仍有四个请求与 AR 不同。保留两组结果供验证器回放和跨硬件复测。 [逐请求对照](summary.json)

在同一并发 64 负载上再跑两个窗口，仅为上述两张图采集 DELTA 流原始 logprobs。两臂每窗均为 60/64 与 AR 一致。分歧处的 prompt token 和先前生成序列一致，投影和借用的候选分数也逐项相同。索引 7 的两个最高候选在 AR 相差 0.25 nats，在两臂打平。索引 28 的两个最高候选在 AR 打平，在两臂相差 0.25 nats。回放结果记录了分数和实际输出。目标隐藏状态与词表投影的各自影响仍待进一步拆分。 [AR trace](raw/vllm_delta_trace_ar.json.gz) · [投影 trace](raw/vllm_delta_trace_projected.json.gz) · [借用 trace](raw/vllm_delta_trace_borrowed.json.gz)

### Ragged 草稿主干批处理

保持 LM head 批大小 16，在每请求单独前向与最多 8 请求的主干前向间做配对。每组将真实上下文和历史统一填充，注意力屏蔽填充位置。各请求独立保留其已提交前缀和私有 KV。两种表示在并发 16 和 64 的全部请求均完成。 [投影 1](raw/vllm_forward_batch_projected-1.json.gz) · [投影 8](raw/vllm_forward_batch_projected-8.json.gz) · [借用 1](raw/vllm_forward_batch_borrowed-1.json.gz) · [借用 8](raw/vllm_forward_batch_borrowed-8.json.gz)

| 并发 64 | 单请求主干 token/s | 批量主干 token/s | 主干调用数 | 目标 KV blocks | 与单请求主干输出一致 |
|---|---:|---:|---:|---:|---:|
| 投影 | 334.0 | 574.2 | 803 → 109 | 3,678 → 2,988 | 38/64 |
| 借用 | 304.4 | 538.8 | 887 → 117 | 3,678 → 3,389 | 64/64 |

借用在并发 16 与自身基线有 49/64 个请求一致，两个并发点的私有视觉行峰值均为 0。批量主干的临时 KV、投影和掩码缓冲计入引擎的显存准备。一致性列以同表示的单请求主干为参照。22 项 CUDA 专项通过。 [CUDA 测试](raw/vllm_forward_batch_cuda.xml.gz) · [完整对照](summary.json)

三臂还以相同的并发 64 数据启用 `VLLM_BATCH_INVARIANT=1`。AR 为 564.7 token/s，投影批处理为 490.2 token/s，借用批处理为 470.7 token/s。三臂 TPOT P99 分别为 95.1、110.4、117.2 ms。原生目标块数分别为 4,722、3,000、3,401。两条草稿路径各有 60/64 与 AR 一致，首次分歧仍落在相同的两张图和索引 7、28。借用保持 0 个私有视觉行。 [AR](raw/vllm_invariant_forward_ar64.json.gz) · [投影](raw/vllm_invariant_forward_projected64.json.gz) · [借用](raw/vllm_invariant_forward_borrowed64.json.gz)

## 接线、训练与分片范围

- SGLang 的转换器用真实公开 8B DFlash 权重生成 native config，校验 36 个张量和目标几何，源导出与转换后权重 SHA 相同。vLLM 分发目录携带原 checkpoint SHA。两边的 worker 接线通过代表性 batch 路由、拒绝后截断、请求重排、页指针身份和 CUDA 绑定对照。SGLang 原生进程和两套引擎的跨硬件接纳容量需独立验证。[SGLang 收据](raw/sglang_8b_bridge.json.gz) · [vLLM 分发信息](raw/vllm_8b_dispatch_config.json.gz)
- DFlare 小型真实 Qwen3-VL fixture 从同一初始权重先执行视觉 EDR，再从其 SHA 对应权重执行 cached on-policy TV。两阶段都更新了每层标量融合权重，继续产物可作为 DFlare checkpoint 加载。大样本收敛、任务分数和相同 GPU 时间的算法对照需要后续资源。
- 两 rank Gloo 测试确认 Q 和 cutoff 的异步 gather 发起后先执行本地文本/噪声 QK，再等待读取视觉查询。视觉 MAX 也与本地归一化、V 乘法交叠。输出、梯度及 AdamW 与 dense 对照一致。NCCL 重叠量与真实长视频吞吐需多卡实测。

初次桥接验证的本地全量测试 1,296 项通过、34 项跳过，4090 专项 111 项通过。真实 vLLM 冒烟后的全量为 1,331 项通过、35 项跳过，4090 原生专项 20 项通过。本轮加入外部面板、连续地址和 head 批处理后，全量 1,355 项通过、38 项跳过，head 批处理相关的 CUDA 专项 26 项通过。 [初次本地测试](raw/native_v2_cpu.xml.gz) · [原生冒烟测试](raw/vllm_review_cuda.xml.gz) · [本轮全量](raw/vela_continuation_cpu.xml.gz) · [本轮 CUDA](raw/vllm_head_batch_cuda.xml.gz)

[复现命令](REPRODUCE.md) · [复算汇总](summary.json) · [归档 SHA256](SHA256SUMS) · [扩大实验手册](../../docs/vela-v2-scale.md) · [引擎启动手册](../../docs/serving-bridge.md)
