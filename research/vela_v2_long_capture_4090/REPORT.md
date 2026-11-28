# VelaDraft V2 长视频按需捕获 4090 实测

用 Video-MME `625` 的同一段 34 分 44.4 秒原片，在一张 RTX 4090 上把原生视频捕获推到 **135,168 个视频 token**。32K 的配对实验中，Qwen3-VL-8B 按需保留隐藏层后，捕获峰值 allocated 从 **39.19 降到 24.20 GiB（−38.25%）**。四次测量的 BF16 特征与 MRoPE 位置 SHA‑256 分别一致。 [数据与复算](summary.json)

## 按需保留隐藏层

原生 HF 全层捕获会记录目标模型的所有隐藏层。按需模式只记录契约中指定的 decoder 输出，按 HF 语义保留 DeepStack 残差所处阶段以及最后层归一化后的张量。可选视觉探针和最终隐藏层仍可使用对应输出。该对照衡量完整捕获路径，包括目标视觉前向的隐藏层物化差异。 [HF 5.12.1 Qwen3-VL](https://github.com/huggingface/transformers/blob/v5.12.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) · [HF 采集语义](https://github.com/huggingface/transformers/blob/v5.12.1/src/transformers/utils/output_capturing.py)

| 33,792 视频 token，35,203 总位置 | 捕获时间中位数 s | 峰值 allocated GiB | 峰值 reserved GiB |
|---|---:|---:|---:|
| HF 全层 | 9.185 | 39.19 | 42.07 |
| 按需捕获 | 9.190 | 24.20 | 26.24 |

每种模式在同一 256 帧输入上各测两次，按全层、按需、按需、全层顺序启动独立进程。模型、问题、48 个答复 token、输入帧和提示 token 均做一致性核对。32K 的额外行分块校验使用 32,768 行为上限，仍得到一致的特征和位置哈希，峰值 allocated 为 **23.02 GiB**。 [配对全层](raw/capture32-all-a.json.gz) · [配对按需](raw/capture32-selected-a.json.gz) · [行分块校验](raw/capture32-selected-rope.json.gz)

## 64K 与 128K 显存边界

| 真实输入 | 执行路径 | 结果 | 捕获峰值 allocated GiB | 捕获时间 s |
|---|---|---|---:|---:|
| 512 帧，67,584 视频 token | HF 全层 | CUDA OOM，视觉 RoPE | — | — |
| 512 帧，67,584 视频 token | 按需捕获 | 完成 FeatureStore | 32.04 | 22.28 |
| 1,024 帧，135,168 视频 token | 按需捕获，默认 allocator | CUDA OOM，视觉 RoPE | — | — |
| 1,024 帧，135,168 视频 token | 按需捕获与视觉 RoPE 行分块 | CUDA OOM，decoder MLP | — | — |
| 1,024 帧，135,168 视频 token | 按需捕获与 expandable segments | CUDA OOM，视觉 RoPE | — | — |
| 1,024 帧，135,168 视频 token | 按需捕获、视觉 RoPE 行分块与 expandable segments | 完成捕获和特征哈希 | 42.99 | 63.03 |

失败行以原始 CUDA 退出状态和调用栈记录。视觉 RoPE 行分块在更小的区间调用原生 Q/K 公式，保留计算 dtype 和所有原始视频位置。128K 的序列含 140,597 个总位置，成功捕获的峰值 reserved 为 44.91 GiB。显存读数来自一次同步的完整特征捕获阶段。 [64K 参考异常](raw/capture64-all.log.gz) · [128K 行分块默认 allocator](raw/capture128-selected-rope.log.gz) · [128K 成功原始记录](raw/capture128-expandable-rope-chunked.json.gz)

## 实际 NCCL 训练

64K 和 128K 均将完整特征落盘，从同一第 75,000 步 DFlash 权重各执行四次单进程 NCCL 更新。每次更新有 16 个锚点块与 112 个监督槽位，视觉分块固定为 1,024 行。首步用于预热。训练计时使用 CUDA 同步窗口，包含 mmap 及输入物化、前反向、归约调用和 AdamW。 [64K 训练](raw/train64.json.gz) · [128K 训练](raw/train128.json.gz)

| 视频 token | 总位置 | 稳态整步中位数 s | 峰值 allocated GiB | 峰值 reserved GiB |
|---:|---:|---:|---:|---:|
| 67,584 | 70,334 | 2.370 | 28.61 | 31.95 |
| 135,168 | 140,597 | 4.724 | 44.65 | 46.27 |

64K 训练特征和修订后独立捕获的特征与位置哈希一致。128K 落盘捕获用时 62.96 秒，得到与独立计时臂相同的特征与位置，生成 3,457,711,281 字节的离线 shard。实验盘的两个 store 指向相同的已校验冻结头，以减少复制。128K 捕获和训练使用 expandable segments，64K 使用默认 allocator。单进程计时和两种 allocator 设置随原始命令归档。 [128K FeatureStore 元数据](raw/capture128-stored.json.gz) · [实际 128K 命令](raw/run-train128.sh.gz)

本地全量 CPU 回归 1,446 项通过、45 项跳过，覆盖变长视频的前后契约、最终归一化与视觉探针、嵌套及异常时的 hook 回收、原子发布和视觉 RoPE 的 BF16 等价。八卡实测通信与端到端吞吐仍需对应硬件。 [CPU 回归](raw/cpu-regression.xml.gz) · [复现命令](REPRODUCE.md) · [完整性校验](SHA256SUMS)
