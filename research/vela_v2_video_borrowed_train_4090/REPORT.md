# 原生长视频借用 KV 续训

## 路径与匹配条件

`train-opd --video-panel` 接入 Qwen3-VL 借用视觉 KV，支持按需教师层和打包锚点。教师缓存以原始 token ID 和模型归属核对请求身份，保留原生视频 MRoPE。借用路径读取冻结目标层的 post-RoPE K/V，并对锚点之前的视觉位置按已记录行预算截断。文本与噪声由草稿投影，打包时按锚点隔离。留出入口从 checkpoint 恢复借用层和视觉预算。 [训练入口](../../vlm_dflash/dflash/train_opd.py) · [留出入口](../../scripts/benchmark_native_video_acceptance.py) · [复现](REPRODUCE.md)

单张 RTX 4090 使用 Video-MME `625` 的真实 33,792 视觉 token 和 DFlash 发布权重。四臂均用选层教师、8,192 行的教师 MLP 分块、树式分支、BF16 与 fused AdamW。每步四个锚点，八条实际教师分支及 28 个草稿候选槽。借用层为 1、17、33，预算 1,024 行。两次正反序配对各执行三步，每个进程的后两步进入稳态读数。 [训练输入](raw/train.jsonl.gz)

每步的草稿前向用 CUDA 事件测量，训练结束后统一读取。整步同步墙钟包括媒体准备、教师预填充、教师分支、草稿前反向和 AdamW。 [计时代码](profile_train.py)
