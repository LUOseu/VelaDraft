# 复现原生紧凑目标 CUDA Graph

使用 SGLang 0.5.23、Qwen3-VL-8B 和 DFlash 第 75,000 步发布权重。按输入准备手册生成原生 draft 目录和 16 张短图面板。CUDA 运行采用同一份本地模型和数据。引擎选项为 Triton、16 行 KV 页和 PyTorch sampling backend。关闭内建目标图，保持路由 `attention:32:33` 和 Triton 页上打分。 [模型及面板准备](../vela_v2_sglang_4090/REPRODUCE.md) · [精确引擎选项](raw/options.json.gz)

在 GPU 主机上解压以下启动脚本。脚本中的 `base` 和 `envdir` 对应该次实验资产与 Python 环境。将提交 `d692053` 的运行源码和提交 `748efd0` 的本目录审计脚本放在 `WORK/code`，并创建空的 `WORK/out`。从代码根目录可用 `gzip -dc .../raw/source.sha256.gz | sha256sum -c -` 核对关键实现与实测版本。

```bash
mkdir -p "$WORK/out"
gzip -dc raw/run.sh.gz >"$WORK/run.sh"
gzip -dc raw/run-audit-matched.sh.gz >"$WORK/run-audit-matched.sh"
bash "$WORK/run.sh" "$WORK" graph-a eager-a eager-b graph-b dense
bash "$WORK/run-audit-matched.sh" "$WORK"
```

吞吐各臂单独启动进程，使用并发 1、8、16，各两轮，每轮 32 个请求。每个进程以 8 个请求预热。使用第二轮窗口汇总吞吐。图和 eager 保持同一静态宽度，稠密对照保留 8 行完整宽度。独立审计使用并发 2、8、16，各 16 个请求。审计对每轮恢复采样的原生槽位后执行重放，逐层核对所有目标 K/V。

```bash
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --output /tmp/vela-compact-graph-summary.json
cmp summary.json /tmp/vela-compact-graph-summary.json
```
