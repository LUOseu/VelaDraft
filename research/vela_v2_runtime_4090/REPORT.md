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

实时选位在这个小面板的贪婪接受与固定同预算借用相近。缩短预算减少提议位置，但会增加轮数。考虑每轮开销后减少了 15 轮，完整墙钟接近固定实时路由。两个 profile 用首轮各固定宽度的真实验证耗时和初始 prompt 长度桶，部署侧不同并发的调度成本需要分别标定。[验证时间 profile](raw/qwen3vl8b_adaptive_live.json.gz) · [含轮成本 profile](raw/qwen3vl8b_adaptive_live_round_cost.json.gz)

在小型真实 Qwen3-VL CPU 模型上，三张校准图的独立线性和树 profile 驱动一次留出图运行。选到 5 次打包树和 8 次线性宽度 0，14 次目标 forward，生成 16 个 token 与 AR 相同。硬件与 batch 或上下文桶不匹配时，树候选不参与该次选择。大批量的线性宽度仍由已测成本表分配。[CPU 选型实测](raw/mode_switch_cpu.json.gz)

## 原生启动、训练与分片范围

- SGLang 的转换器用真实公开 8B DFlash 权重生成 native config，校验 36 个张量和目标几何，源导出与转换后权重 SHA 相同。vLLM 分发目录携带原 checkpoint SHA。两边的 worker 接线通过代表性 batch 路由、拒绝后截断、请求重排、页指针身份和 CUDA 绑定对照。完整原生进程、原生接纳容量和吞吐是单独验收项。[SGLang 收据](raw/sglang_8b_bridge.json.gz) · [vLLM 分发信息](raw/vllm_8b_dispatch_config.json.gz)
- DFlare 小型真实 Qwen3-VL fixture 从同一初始权重先执行视觉 EDR，再从其 SHA 对应权重执行 cached on-policy TV。两阶段都更新了每层标量融合权重，继续产物可作为 DFlare checkpoint 加载。大样本收敛、任务分数和相同 GPU 时间的算法对照需要后续资源。
- 两 rank Gloo 测试确认 Q 和 cutoff 的异步 gather 发起后先执行本地文本/噪声 QK，再等待读取视觉查询。视觉 MAX 也与本地归一化、V 乘法交叠。输出、梯度及 AdamW 与 dense 对照一致。NCCL 重叠量与真实长视频吞吐需多卡实测。

本地全量测试 1,295 项通过、34 项跳过，4090 专项 111 项通过。 [本地测试](raw/native_v2_cpu.xml.gz) · [CUDA 测试](raw/native_v2_final_cuda.xml.gz)

[复现命令](REPRODUCE.md) · [复算汇总](summary.json) · [归档 SHA256](SHA256SUMS) · [扩大实验手册](../../docs/vela-v2-scale.md) · [引擎启动手册](../../docs/serving-bridge.md)
