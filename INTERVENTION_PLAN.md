# VelaDraft V2 干预实验

锚点压紧、LPT 和分块 CE 用于强基线。单遍视觉注意力用于动态 Top-K 路由。既有 KL 代理与多保真控制变量的实测保留作消融。确定性重放使用已经验证的版本。新开发集中在高分辨率稀疏训练、共享视觉主干蒸馏、以及同一表示贯通训练和高负载部署。

## P0 借用视觉 K/V 生死判决

- 将 step-75000 权重的历史 −0.262 AL 视为换表示后的留出差距。Q 与目标 K/V 的表示失配是待验证解释。全高层映射与足量适配是本实验变量。
- 四臂使用同一份随机初始化、文本捕获层、参考顺序、打包锚点和参考 CE。比较 Full Projected、Top-K Projected、Full Borrowed、Top-K Borrowed。借用使用 `[24,28,33]` 的原始目标 K/V。Top-K 在两个臂中依据相同的提示末 token 注意力从视觉位置选取，再按原位置访问。短 OCR 答案从提示末尾预测首个答案 token，损失在答案尾部或监督间隙截断。
- 长程训练至少使用 10,000 个实际提供监督的不同图文样本并包含 OCR 和 Chart 数据。统计基于真实训练日志。OCRBench、ChartQA、ALLaVA 各用至少 100 张内容互斥留出图。两臂都用 SDPA 草稿注意力、贪婪续写和逐 token AR 对齐，报告每组 AL、组间等权平均、配对图像区间及实际生成长度。72 小时资源窗口内，以等权平均的 Projected − Borrowed AL 判定。差值 ≤0.03 进入高并发容量验证，>0.10 转向 Top-K 加共享投影或低秩视觉 K/V 压缩，中间区域保留未决。区间用于说明点估计的精度。

在有相应数据和 checkpoint 空间的节点生成并执行计划。三个留出路径分别是可供项目现有 `heldout_panel` 读取的 prepared run，含 `data/val.jsonl`、`data/data.jsonl` 和 `data/meta.json`。训练 run 需含 `regen/target_data.jsonl`、`data/meta.json` 与图像文件。训练的 `source`、`dataset` 或 `id` 需要能识别 OCR/Chart 来源。

```bash
python scripts/run_p0_borrowed_pair.py prepare --work "$P0" --config "$CFG" \
  --train "$TRAIN" --ocrbench "$OCR" --chartqa "$CHART" --allava "$ALLAVA" \
  --scaled --epochs 3 --grad-accumulation-steps 8 --anchors 32 --visual-budget 128 --routed-topk \
  --reference-prefill-cache "$P0/reference-cache" --gpu-hour-budget "$P0_GPU_HOURS" --quality-target 2.5
python scripts/run_p0_borrowed_pair.py run-all --work "$P0" --devices 0 1 2 3 --evaluate
python scripts/run_p0_borrowed_pair.py summarize --work "$P0"
```

在一张卡上使用 `--devices 0` 顺序执行。设备列表使用当前分配的物理索引或 UUID，每个子进程仅看到自己的 `cuda:0`。共享初始化和教师缓存完成后，四臂各写独立训练目录和分配 receipt。重跑会跳过已验证的训练并从现有 `opd_last.pt` 恢复未完成的臂。训练提前走完整个 epoch 计划时，仅评估已到达的时间点与最终权重。`--routed-topk` 对 Projected Top-K 使用 atomic Routed VelaAttn，对 Borrowed Top-K 使用冻结视觉 K/V 的分片反向；两条 Full 臂沿用原对照。每臂计入完整的共享准备，并分别报告优化器计时、实际分配 GPU-hours 和评估成本。

持久盘通过 `scripts/prepare_p0_assets.py` 整理并验收。用真实 raw root 执行 `stage-regeneration`，再用 `stage-eval` 与 `stage-video` 整理三个评估集和原生长视频特征。最终 `prepare --out "$ASSETS"` 收纳训练、评估与三个视频长度的原生 capture root，`verify --root "$ASSETS"` 复核逐文件内容与 tensor 结构。单卡 32 样本的缓存均值约 11.8 MiB/例，10K 同分布样本的缓存约需 115 GiB，另需为原始媒体、特征和滚动 checkpoint 预留空间。

需要计入共同再生时，用 `python -m scripts.p0_time_to_quality --receipt "$REGEN_RECEIPT" --artifact "$TRAIN/regen/target_data.jsonl" -- <再生命令>` 记录生成的文件与 GPU 分配时长。准备计划时追加 `--common-preparation-receipt "$REGEN_RECEIPT"`，全部方法计入这笔共同成本。

竞品通过 `scripts/run_p0_competitors.py register-driver` 注册固定 Git 版本的驱动，可用 `smoke --method dflash_edr|speculators_dflash|specforge_mmflash` 对 32 条冻结参考做开发验证。SpecForge 计入有图与无图两遍 Visual-KL。用 `evaluate-projected` 让经核验的 VelaDraft Projected checkpoint 进入相同的原生引擎终评。优先使用同版本 vLLM，先对齐完整 prompt token，再比较原生 AR 与投机输出和验证轮数。Borrowed 的原生评估另需目标视觉页插件。

## P1 高并发吞吐交叉点

- 主对照在每个引擎内部使用同一 target、输入与到达轨迹、设备、精度、核实现、输出限制和测量窗口。分别运行原生 AR、全宽批量草稿和 MM-D-cut。闭环并发为 1、8、16、32、64，并同时报告实际引擎批大小。主要目标是在并发 16/32/64 验证正加速，目标为 1.3×。另测固定宽度 0/1/2/3/7 草稿槽作为执行与路由的分解对照。
- `0` 草稿槽与每请求仍执行一个锚点验证行分开记账。只有实际跳过草稿前向的运行才记作 AR 旁路。记录实际目标行、图命中和回退、Radix 命中、AL、P50/P99 TPOT、吞吐与失败请求。吞吐基于已完成 token 与实际窗口耗时。按输入相同的独立进程核对贪婪输出。
- 当前 SGLang 借用 worker 会拒绝 Radix，原因是命中前缀仍须补齐草稿文本特征与视觉页所有权。它的内置 target graph 与静态/学习型紧凑宽度还互斥，现有插件精确目标图只在已测范围内验证。P1 接线首先解决高批量紧凑验证和同一 graph/Radix 口径。两臂均关闭 Radix 的结果可作为单列执行诊断。启用 Radix 的借用结论须由实际缓存命中与逐 token 一致性支撑。vLLM 使用同样的对照要求，保留每个引擎自己的原生 AR。

## P2 大算力证据

| 缺口 | 启动前核对 | 需归档的读数 |
|---|---|---|
| 4K–16K Routed/Exact VelaAttn 的 Roofline | 可读 Nsight Compute 硬件计数器，等输入、同 dtype、同掩码的 FlexAttention 对照 | 分前向和训练前反向的 DRAM 字节、Tensor Core 利用率、核时延、峰值显存与实际有效监督行 |
| 8 卡 NCCL 长视频 VS-CSBP | 同节点可用 8 卡、链路拓扑及已捕获的 32K/64K/128K 视频特征。使用 `scripts/train_visual_sharded.py --backend nccl --context-parallel-size 8 --profile-phases` | 各 rank 梯度与参数一致性、实际 NCCL 通信、掉卡/续训、最慢 rank 的整步时间和每卡峰值 |
| Qwen3.5-9B 与 Qwen3.6-35B-A3B | 冻结目标版本、DFlash 家族对照、相同多模态输入与输出协议 | 训练收敛、同模型 MMFlash/Uni-LaSpec 对照、各引擎原生 AR 与投机吞吐 |
| 数万样本 Time-to-Quality | 统一再生与视频混训数据，冻结留出集与真实 GPU 小时预算 | 学习曲线、达到同质量的总时间、端到端与教师分支阶段分别计时 |

开发范围聚焦 Routed atomic 和 BF16 视觉分片。Exact VelaAttn、Routed owner 和 SGLang 路由归约保留既有证据。`scripts/benchmark_visual_sharding_bf16.py` 在 H32/HKV8/D128、32K/64K/128K 下比较 BF16 Tensor Core 与 IEEE FP32 的前反向，并分别测量冻结视觉 K/V 和可训练视觉 K/V。硬件计数器使用 Nsight Compute 原始 CSV，GPU 未开放计数器时保留 CUDA Event 和指令核验。

双卡或八卡接入后可逐个执行 32K、64K、128K 合成上下文排雷。真实视频对照改为传入同一份 `--features`、`--contract`、`--checkpoint`，按实测视觉长度报告。每一配置独立目录，恢复沿用原精度、rank 数和模型摘要。

```bash
python scripts/run_visual_sharded_matrix.py --ranks "$NCCL_RANKS" --out "$RUNS/shard-fused" --fused-visual
python scripts/run_visual_sharded_matrix.py --ranks "$NCCL_RANKS" --out "$RUNS/shard-baseline"
```

矩阵启动器会在 60 秒内核对可见设备和 NCCL 支持，之后启动进程组。中断后重跑同一命令，已完成的配置跳过，其余配置从最近提交的状态恢复。捕获数据用 `--capture-manifest` 传入按上下文长度索引的特征库、contract、初始权重与 SHA-256。
