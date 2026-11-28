# Qwen3-VL-8B 外部逐槽与 OCRBench 评分

单张 RTX 4090 使用两个可复现的 16 图面板。OCRBench 取自官方 v1 测试集，按五个组成部分采样。ALLaVA 取自发布的 LAION 指令训练池。解码像素哈希显示两组各 16 张独立图，都与本轮 DFlash 续训使用的 64 张训练图无重合。发布权重的训练图像级重合情况仍待核对。 [OCRBench v1 原始来源](https://github.com/Yuliang-Liu/MultimodalOCR/blob/e274aff1ac7564c2d7b96b2d61b6c6f48eb891ac/OCRBench/README.md) · [ALLaVA 固定来源](https://huggingface.co/datasets/FreedomIntelligence/ALLaVA-4V/blob/0fd42fce5c047d387a4bb5318d588eae9a9797f0/README.md) · [像素核对](raw/external-pilot-overlap.json.gz)

## 两阶段 DFlash 与发布版 DFlash2

每图最多选 4 个锚点和 32 个生成 token，以串行目标教师作参照。DFlash Stage 2 从 Stage 1 的 64 步 off-policy TV checkpoint 继续 64 步 on-policy TV，归档校验了父权重 SHA。DFlash2 使用公开发布权重作为独立对照，带实际候选 selector。两面板的候选预算均为 Top‑16。 [DFlash 续训来源](../vela_v2_validation_4090/REPORT.md) · [DFlash2 发布权重](https://huggingface.co/khazic/veladraft-qwen3vl8b-200k-dflash2/tree/def63d3a364adfc0ebac4af59955ddb392b4fa04) · [发布文件 SHA](raw/dflash2-source.json.gz)

| 面板 | DFlash Stage 1 MAL | DFlash Stage 2 MAL | DFlash2 MAL | DFlash2 自条件首槽 trunk Top‑16 | DFlash2 自条件首槽 selector |
|---|---:|---:|---:|---:|---:|
| ALLaVA | 2.909 | 2.994 | 3.261 | 98.4% | 90.6% |
| OCRBench | 3.688 | 3.737 | 4.116 | 100.0% | 87.7% |

每个 checkpoint 在各面板的串行贪婪 rollout 都有 16/16 个请求与目标逐 token 一致。DFlash Stage 1 和 2 的实际目标前向数在 ALLaVA 均为 545，在 OCRBench 均为 305。MAL 含每轮 bonus。

匹配请求、锚点和槽位后，ALLaVA 的 DFlash 教师前缀 `1−TV` 从 0.481 到 0.494，自草稿前缀从 0.490 到 0.500。OCRBench 两项分别从 0.658 到 0.669、从 0.664 到 0.658。自草稿前缀的分布重叠在各自实际提议历史上计算。每个槽的支持样本数、trunk 命中、selector 命中和首拒位置均保存在原始结果。 [ALLaVA DFlash](raw/allava-dflash-oracle.json.gz) · [OCRBench DFlash](raw/ocrbench-dflash-oracle.json.gz) · [ALLaVA DFlash2](raw/allava-dflash2-oracle.json.gz) · [OCRBench DFlash2](raw/ocrbench-dflash2-oracle.json.gz)

## OCRBench 配对采样

用 DFlash Stage 2 对 16 图和 3 个种子做配对，每条回答最多 64 token。T=0 和 T=1 各有 48/48 对与 HF 目标输出逐 token 一致。按作者的 OCRBench v1 规则，T=0 两臂的子集得分均为 45/48，T=1 均为 43/48。结果覆盖该子集上的逐 token 对照、参考得分和逐任务图像级 bootstrap。完整 OCRBench、DFlash2 同源两阶段训练及原生部署对照需要各自的实验。 [作者评分代码](https://github.com/Yuliang-Liu/MultimodalOCR/blob/f5cbec66817b643f732f11cdc7b3a550963b70dc/OCRBench/scripts/GPT4V.py#L98-L122) · [配对原始结果](raw/ocrbench-dflash-sampling.json.gz)

[复现命令](REPRODUCE.md) · [复算汇总](summary.json) · [归档 SHA256](SHA256SUMS)
