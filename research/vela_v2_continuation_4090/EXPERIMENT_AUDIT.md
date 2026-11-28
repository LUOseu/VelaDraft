# VelaDraft V2 实验审计

独立审阅者从逐图、逐步与逐次测量复算两轮报告中的数值。训练吞吐、视觉路由前缀总数、贪婪验证轮数、教师回放、KV 算子和 Gloo 对照与归档读数一致。

| 审查项 | 结论与依据 |
|---|---|
| 参考答案来源 | 训练与路由使用目标模型生成的参考轨迹。贪婪一致性使用独立的 target-only 生成。视觉 KL 使用同一答案前缀的图文、无图预测分布。[贪婪评估入口](../../vlm_dflash/eval/run.py) · [路由捕获记录](raw/routing_holdout_provenance.json.gz) |
| 分母与打分 | AL 为总生成 token 数除以总验证轮数。Top‑K 比较固定的 512 个有效块，949/951 是两组匹配前缀总数之比。[复算脚本](summarize.py) · [路由评估脚本](../../scripts/benchmark_visual_routing_readout.py) |
| 结果与溯源 | 性能和接受数字通过复算。续训初始 checkpoint 的归档摘要已按实际文件校正。保存配置文件和规范化运行配置的两种 SHA256 分别记录，四臂各自的日志摘要一致。[归档溯源](raw/continuation_provenance.json.gz) · [准确配置](raw/matched_update_config.json.gz) |
| 执行路径 | 教师计时到后缀隐状态为止，词表投影在等价检验中执行。视觉 EDR 复现命令使用实跑的 Top‑32 探针，独立路由捕获为 Top‑256。[分支计时](../../scripts/benchmark_branch_teacher.py) · [复现说明](REPRODUCE.md) |
| 范围 | 四组各一个种子与 64 次更新。评估共 6 张 ChartQA 和 10 张 COCO 图，每图 32 个生成 token。报告附同一设备的驱动和 PyTorch 显存读数。[评估原始样本](raw/eval_samples_readout64.jsonl.gz) · [硬件记录](raw/continuation_provenance.json.gz) |
| 实验类型 | 贪婪、KL、匹配前缀是模型行为诊断。真实图片上的训练更新和恢复是训练测量。算子、图重放和 Gloo 使用合成张量，记录实际执行时间、分配和数值误差。[结果报告](REPORT.md) |

旧版评估器将文件名中的 `init` 统一标成了随机初始化，实际使用的对照是发布权重的第 75,000 步。原始 JSON 保留历史标签，评估入口现输出初始 checkpoint 角色与实际步数，回归测试覆盖 warm-start。[标签修复](../../vlm_dflash/eval/run.py) · [回归测试](../../tests/test_eval_checkpoints.py)
