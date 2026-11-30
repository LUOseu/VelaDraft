# SGLang 0.5.23 原生视觉 K/V 试验

Qwen3-VL-8B 的 AR、原生 DFlash 投影和 VelaServe 借用在一张 RTX 4090 上分别完成全部 **448 个请求**。借用进程观测到 64 请求的实际提议批次，读取最多 15,096 个有效目标视觉行。首次有效视觉提议验证了目标存储指针一致，借用进程未分配原生草稿 K/V 池。两条投机路径均有与 AR 不同的贪婪输出，高并发吞吐也有下降。 [原始流式请求与复算](summary.json)

## 原生负载

三臂使用同一组 16 张验证图片、同一输入顺序、同样的贪婪采样参数与 BF16 目标。每种负载 64 请求，每个请求最多生成 24 token。引擎走 Triton 注意力，执行单 CUDA replica，关闭 radix 复用、重叠调度和 CUDA Graph。投影臂用仅接线的 Qwen3-VL 隐状态捕获回调，草稿投影、草稿 K/V 和 verifier 仍由 SGLang 的 DFlashWorkerV2 实现。借用臂使用发布 DFlash 权重，草稿层从目标 attention 层 1、17、33 借用可见视觉位置。 [环境与运行命令](REPRODUCE.md) · [AR](raw/load-ar-final-eager.json.gz) · [投影](raw/load-projected-final-eager.json.gz) · [借用](raw/load-borrowed-final-eager.json.gz)

| 客户端负载 | AR token/s | 投影 token/s | 借用 token/s | 投影与 AR 逐 token 一致 | 借用与 AR 逐 token 一致 |
|---|---:|---:|---:|---:|---:|
| 闭环并发 1 | 46.0 | 84.8 | 73.1 | 50/64 | 49/64 |
| 闭环并发 8 | 239.4 | 299.7 | 258.5 | 37/64 | 39/64 |
| 闭环并发 16 | 372.0 | 309.0 | 268.8 | 36/64 | 36/64 |
| 闭环并发 32 | 496.5 | 522.5 | 448.1 | 38/64 | 36/64 |
| 闭环并发 64 | 613.7 | 573.6 | 491.0 | 28/64 | 39/64 |
| Poisson 8 请求/s | 202.5 | 209.6 | 207.8 | 48/64 | 46/64 |
| 两个 32 请求突发 | 585.4 | 560.1 | 530.0 | 47/64 | 41/64 |

并发 64 时，AR、投影和借用的 TTFT P99 分别为 1,871.8、1,878.7、1,916.5 ms，TPOT P99 分别为 87.0、96.9、113.1 ms。投影和借用每轮由原生 verifier 接受的草稿 token 分别为 1.915 和 1.530，均不含 verifier 自己提交的 token。对照出自每臂单个窗口。逐请求的原生完成计数、输出序列、首次分歧位置和客户端时间戳已保存。 [并发和尾延迟原始记录](summary.json)

同一图片在每个负载里重复四次。并发 1 的 AR、投影、借用各有 3/16 张图在本臂内出现不同输出，并发 64 分别为 7/16、6/16、5/16。三臂的重复差异与跨臂差异都纳入归档。这些读数衡量当前配置的可运行性、容量和速度，仍需逐前缀的 native verifier 分数回放才能归因。 [逐图不同输出序列计数](summary.json)

## 原生页和生命周期

AR、投影和借用的目标池容量分别为 100,944、83,936、84,256 token。投影日志还报告了两个 0.48 GB 的原生草稿 K/V 缓冲区。借用臂在 64 路提议观测到最多 2,155 个私有文本行，检查到目标 K/V 存储别名和零原生草稿池。七个负载结束后，借用臂的存活请求和私有文本 K/V 字节数均为零。两图单 token 的 native 试验也完成，覆盖首次预填充后结束的路径。 [投影分配日志](raw/load-projected-final-eager.log.gz) · [借用分配与请求释放](raw/load-borrowed-final-eager.json.gz) · [预填充结束试验](raw/smoke-borrowed-one.json.gz)

开启 CUDA Graph 的双图烟测中，投影和借用均实际捕获了批量 1–8 的 target verification graph，并完成请求。与同配置下的 AR 比较，投影 0/2、借用 1/2 输出逐 token 一致。该烟测记录启动和生成，性能表的七种负载均为 eager。 [AR 图烟测](raw/smoke-ar-graph.json.gz) · [投影图烟测](raw/smoke-projected-graph.json.gz) · [借用捕获日志](raw/smoke-borrowed-graph.log.gz)

固定版本的 stock 投影在启动时缺少 Qwen3-VL 骨干的 hidden-state capture 回调。FlashInfer 预热另遇到默认 NVCC 13.5 与 Torch CUDA 13.0 头文件的兼容问题，替换为匹配的 13.0 工具链后 sampler 的 CUDA 检验通过。长视频、共享前缀、主动 preemption、非贪婪采样和 H20/H200 跨设备验证仍属于后续试验。 [stock 启动日志](raw/smoke-projected-stock.log.gz) · [编译诊断](raw/smoke-borrowed-jit.log.gz) · [采样验证](raw/flashinfer-sampling-linked.log.gz)

[完整复现](REPRODUCE.md) · [文件哈希](SHA256SUMS)
