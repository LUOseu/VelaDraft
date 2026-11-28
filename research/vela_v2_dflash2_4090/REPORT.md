# DFlash2 同源续训和共享视觉前缀实测

在一张 49,140 MiB 的 RTX 4090 上，以发布的 DFlash2 第 75,000 步权重为起点，针对 Qwen3-VL-8B-Instruct 做续训。从同一个离策略 Stage 1 分出 64 步在策略、64 步离策略及等时离策略。在策略分支从现有参考锚点采样后续 7 个 token。Stage 2 三臂使用相同的配置、初始权重和学习率，前 64 步的参考样本、数据游标与锚点数逐步匹配。训练使用原先生成的 64 条参考答案。ALLaVA 和 OCRBench 各取 16 个未与这批续训图像重叠的样本，训练种子只有一组。发布权重的历史训练数据重叠情况未知。 [输入与运行日志](raw/inputs.sha256.gz) · [逐步更新和结果汇总](summary.json)

## 续训成本与接受长度

| 权重 | 本阶段更新数 | 同步更新用时 | ALLaVA MAL | OCRBench MAL |
|---|---:|---:|---:|---:|
| 发布 DFlash2 | — | — | 3.261 | 4.116 |
| Stage 1 离策略 TV | 64 | 11.819 s | 3.220 | 4.116 |
| Stage 2 继续离策略，等步数 | 64 | 10.190 s | 3.241 | 3.944 |
| Stage 2 继续离策略，等时 | 76 | 11.945 s | 3.220 | 3.890 |
| Stage 2 在策略 TV | 64 | 11.940 s | 3.220 | 4.000 |

MAL 为输出 token 总数除以实际投机轮数。每图生成上限为 32 token，ALLaVA 共 512 token，OCRBench 共 284 token。十组贪婪结果合计 160/160 次请求与严格串行目标的输出 ID 完全一致。计时涵盖同步更新期间的图像预处理、目标捕获与打分、前反向和优化器。参考答案预生成在此次训练前完成。 [ALLaVA 原始 Oracle](raw/allava-oracle.json.gz) · [OCRBench 原始 Oracle](raw/ocrbench-oracle.json.gz)

相对等时离策略，Stage 2 在策略的 ALLaVA MAL 差值为 0.000，按图配对 bootstrap 95% 区间为 [−0.073, +0.088]。OCRBench 差值为 +0.110，区间为 [−0.153, +0.498]，只有两张图的验证轮数发生变化。OCRBench 在策略仍比共同的 Stage 1 低 0.116。 [逐图比对与复算](summary.json)

逐槽读数同时保留全词表 unary `1−TV`、真实 selector 的 `1−TV`、目标在候选集合上的概率质量、Top‑16 与 selector 命中。相对等时离策略，在策略 ALLaVA 的 self-draft selector 重叠在 352 个共同位置上增加 1.94 个百分点，MAL 持平。OCRBench 在 265 个共同位置的 self-draft selector 重叠下降 0.36 个百分点，MAL 上升。匹配坐标使用同一图、锚点和槽位，两组可以走不同的草稿前缀。两种读数在这批数据里没有同向变化。Oracle 的缓存串行打分对参考贪婪 token 的 argmax 命中为 350/352 和 251/252，完整串行生成另有上述逐 ID 核验。 [逐槽汇总](summary.json) · [Speculators #1142](https://github.com/vllm-project/speculators/issues/1142)

在策略总计采样 512 条分支，为 3,584 槽获取目标分布。477 槽的每个候选概率都高于目标概率，该槽的重叠项处于零梯度区域，比例为 13.31%。等时离策略为 15.23%。各 TV 臂峰值约 30.03 GiB。另在同一模型上运行了 8 步视觉 EDR，共 3.467 秒，selector 与卷积权重均发生更新。EDR 运行用于核实执行通路。 [在策略逐步日志](raw/stage2_on-updates.jsonl.gz) · [权重变化计数](raw/parameter-changes.json.gz) · [视觉 EDR](raw/visual_edr_smoke-summary.json.gz) · [Top‑K TV 梯度定义](https://arxiv.org/html/2611.00588v1#A2.SS9)

## 共享视觉前缀与树打分

用 Stage 1 生成固定分支，对 8 张图逐张以相同 token 比较三种冻结教师执行。每图 4 个锚点、每锚点 4 条 7-token 分支，视觉长度 66–192 token。每图先预热一轮，再交替测量三轮，共 24 个配对窗口。计时包含视觉和文本计算至教师预测层隐状态，语言模型头投影单独用于数值检查。 [实际分支、计时和数值记录](raw/teacher-shared.json.gz)

| 教师执行 | 合计耗时 | 视觉前向次数 | 对重复预填充的 BF16 argmax 一致 |
|---|---:|---:|---:|
| 每条分支独立重做图文预填充 | 16.859 s | 384 | 896 / 896 |
| 单遍图文预填充，串行打分 | 10.223 s | 24 | 885 / 896 |
| 单遍图文预填充，共享祖先树打分 | 1.700 s | 24 | 889 / 896 |

共享视觉和文本预填充由 16.859 降到 10.223 秒，约 1.65×。树路径把 768 个分支后缀位置合为 472 个节点，并在一次文本解码器调用中打分。总耗时再降 6.01×，两个改动叠加为 9.92×。树打分的最大隐状态相对 L2 差为 1.72%，7 个 argmax 差异都出现在字面参考的并列最高分位置。这个倍率覆盖教师子阶段。 [实测汇总](summary.json) · [公开 SpecOPD 教师路径](https://arxiv.org/html/2611.02846v1#A4.SS3)

## 输出一致性与导出

Stage 2 在策略权重在 16 个 OCRBench 样本、三个种子、32-token 上限下，严格 HF 串行校验在 T=0 和 T=1 均是 48/48 逐 ID 一致。按 OCRBench v1 参考答案打分，两条路径在 T=0 各为 42/48，在 T=1 各为 40/48。T=1 有 9 张图在三个种子间出现不同的目标输出。该对照使用相同目标 RNG 流和贪婪 DFlash2 草稿，T=1 的平均同步用时由 0.429 s 增至 0.500 s。 [配对输出和评分](raw/ocrbench-sampling.json.gz)

标准 HF 导出保留在策略目标、候选宽度、前驱类型和父 checkpoint SHA256。真实 4090 产出的 Stage 2 重新加载后，51 个张量与原 checkpoint 数值逐项相等。权重和导出原件存放在该主机的 `/dev/shm`。仓库测试 1,377 项通过、44 项跳过。4090 环境专题测试 118 项通过、1 项跳过。 [导出验真](raw/export-verification.json.gz) · [目标权重散列](raw/target-assets.sha256.gz) · [本地测试](raw/cpu-qa.xml.gz) · [4090 测试](raw/cuda-qa-verified.xml.gz) · [复现命令](REPRODUCE.md) · [校验文件](SHA256SUMS)
