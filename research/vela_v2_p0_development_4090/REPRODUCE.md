# 复现 4090 开发对照

运行使用的训练、随机初始化及评估源码对应提交 `f790980`，文件摘要见 `raw/source-sha256.txt.gz`。4090 节点的 PyTorch、Transformers 及驱动版本见 `raw/versions.txt.gz` 和 `raw/gpu.csv.gz`。

## 数据和运行

`VELA_ASSET_ROOT` 下需要包含现有 `venv/bin/python` 和 `pilot_v2` 资产。后者包含指向本机 Qwen3-VL-8B 目标的 `config.json`、prepared 图像和切分、再生参考 `regen/target_data.jsonl`。本次使用 64 条再生参考和同一 prepared run 的 16 条留出。再生文件、切分、元数据和图像内容交集见 `raw/data-audit.json.gz`。

以下命令在仓库根目录运行。选择有足够空间的 `VELA_CHECKPOINT_VOLUME`，同时容纳约 1.2 GiB 的共同初始权重和约 1.2 GiB 的单臂最终权重。训练、评估和产物复制由同一个脚本完成。

```bash
work=$(mktemp -d "${TMPDIR:-/tmp}/vela-p0-dev.XXXXXX")
scratch=$(mktemp -d "${VELA_CHECKPOINT_VOLUME:?}/vela-p0-dev.XXXXXX")
mkdir -p "$work/code"
git archive f790980 | tar -xf - -C "$work/code"
nohup bash "$work/code/research/vela_v2_p0_development_4090/run.sh" "$work" "$scratch" \
  > "$work/driver.log" 2>&1 < /dev/null &
```

本次 Projected 先完成评估。控制连接中断后，Borrowed 续接时核验了同一初始化文件的 SHA-256，从第 0 步开始。Triton rollouts 和 SDPA 对照读取同一 Borrowed 最终权重的硬链接。现有脚本在清理该权重前连续完成两种评估。它也接受第三个实参 `borrowed`，用于 Projected 已完成时接续另一臂。

训练单臂 checkpoint 评估完成后从临时盘回收。归档包括初始和最终 checkpoint 的 SHA-256、每步训练记录、每轮提议接受事件与目标输出。

## 重算归档

```bash
cd research/vela_v2_p0_development_4090
shasum -a 256 -c SHA256SUMS
python3 summarize.py > /tmp/vela-p0-development-summary.json
diff -u summary.json /tmp/vela-p0-development-summary.json
```

正式 P0 使用独立的启动器、数据规模和留出集。[干预实验方案](../../INTERVENTION_PLAN.md)
