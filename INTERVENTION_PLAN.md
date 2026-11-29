# VelaDraft V2 干预实验

锚点压紧、LPT 和分块 CE 用于强基线。单遍视觉注意力用于动态 Top-K 路由。既有 KL 代理与多保真控制变量的实测保留作消融。确定性重放使用已经验证的版本。新开发集中在高分辨率稀疏训练、共享视觉主干蒸馏、以及同一表示贯通训练和高负载部署。

## P0 借用视觉 K/V 生死判决

- 将 step-75000 权重的历史 −0.262 AL 视为换表示后的留出差距。Q 与目标 K/V 的表示失配是待验证解释。全高层映射与足量适配是本实验变量。
- 两臂使用同一份随机初始化、同一文本捕获层、DFlash 架构、种子、参考顺序、优化器、上下文预算和监督槽。借用使用 `[24,28,33]` 的原始目标 K/V。投影从同一批可见视觉位置生成草稿 K/V。默认共同预算为前 128 个视觉行，修改预算时两臂必须同步。两臂都用打包锚点与参考 token 交叉熵，从头学习各自部署的表示。短 OCR 答案可从提示末尾预测首个答案 token，损失在答案尾部或监督间隙截断。
- 长程训练至少使用 10,000 个实际提供监督的不同图文样本并包含 OCR 和 Chart 数据。统计基于真实训练日志。OCRBench、ChartQA、ALLaVA 各用至少 100 张内容互斥留出图。两臂都用 SDPA 草稿注意力、贪婪续写和逐 token AR 对齐，报告每组 AL、组间等权平均、配对图像区间及实际生成长度。72 小时资源窗口内，以等权平均的 Projected − Borrowed AL 判定。差值 ≤0.03 进入高并发容量验证，>0.10 转向 Top-K 加共享投影或低秩视觉 K/V 压缩，中间区域保留未决。区间用于说明点估计的精度。

在有相应数据和 checkpoint 空间的节点生成并执行计划。三个留出路径分别是可供项目现有 `heldout_panel` 读取的 prepared run，含 `data/val.jsonl`、`data/data.jsonl` 和 `data/meta.json`。训练 run 需含 `regen/target_data.jsonl`、`data/meta.json` 与图像文件。训练的 `source`、`dataset` 或 `id` 需要能识别 OCR/Chart 来源。

```bash
python scripts/run_p0_borrowed_pair.py prepare --work "$P0" --config "$CFG" \
  --train "$TRAIN" --ocrbench "$OCR" --chartqa "$CHART" --allava "$ALLAVA"
python scripts/run_p0_borrowed_pair.py run --work "$P0" --stage init
python scripts/run_p0_borrowed_pair.py run --work "$P0" --stage train-projected
python scripts/run_p0_borrowed_pair.py run --work "$P0" --stage train-borrowed
for arm in projected borrowed; do
  for panel in ocrbench chartqa allava; do
    python scripts/run_p0_borrowed_pair.py run --work "$P0" --stage "eval-$arm-$panel"
  done
done
python scripts/run_p0_borrowed_pair.py summarize --work "$P0"
```

两臂可在匹配的独立节点执行。恢复时在同一计划的 `train-*` 阶段追加 `--resume`。汇总会核验共同父权重摘要、实际监督样本、工作量、留出图像哈希及实际评分 checkpoint。当前 4090 的 64 条再生短图试验只用于开发，通过独立的 1,024 步运行脚本执行。其 16 图读数不进入上述判决。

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
