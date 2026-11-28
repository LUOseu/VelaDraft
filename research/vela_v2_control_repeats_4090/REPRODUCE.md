# 复现等时多保真续训

运行源码固定在提交 `c7c812f`。使用之前的 64/16 图像分割、离线特征、同一冻结目标和发布 checkpoint。主机的资产目录包含 `pilot_v2`、`assets`、`venv` 和单卡锁文件。 [数据准备](../vela_v2_4090/REPRODUCE.md) · [配对协议](PROTOCOL.md)

以下命令从本目录执行。训练进程逐个启动，使用 `/dev/shm` 顺序保留一份当前权重。完成该权重的评估并复制日志后释放临时空间。原始训练记录保存权重 SHA、截止步数、各步样本与锚点身份。

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-environment
export WORK=/path/to/fresh-output
mkdir -p "$WORK/code" "$WORK/out"
git archive c7c812f vlm_dflash scripts tests pyproject.toml | tar -xf - -C "$WORK/code"
gzip -dc raw/run.sh.gz >"$WORK/run.sh"
bash "$WORK/run.sh" "$WORK"
```

若要复跑某一轮已记录的更新序列，使用对应的配置、种子、校正随机种子和更新数。将 `--active-seconds 48 --updates 1024` 替换为 `--updates N`，其中 N 来自该轮训练结果。原始 48 秒协议的截止步数由主机同步墙钟决定。

从同一工作目录运行归档脚本。它只归档训练与评估都结束的组。

```bash
mkdir -p raw
gzip -dc raw/collect.sh.gz >"$WORK/collect.sh"
bash "$WORK/collect.sh" "$WORK" s42-{full,cheap,ht} s73-{full,cheap,ht} s104-{full,cheap,ht} \
  | tar -xf - -C raw
```

低保真前反向合并对照使用另一个空目录。该对照固定发布权重和学习率零，使用独立的 AdamW 状态，两个执行路径交替先跑。每一对共享实际锚点和校正抽样。

```bash
export MERGE_WORK=/path/to/fresh-merge-output
mkdir -p "$MERGE_WORK/code"
git archive 725d958 vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_control_repeats_4090/compare_merged.py | tar -xf - -C "$MERGE_WORK/code"
gzip -dc raw/run-merge.sh.gz >"$MERGE_WORK/run.sh"
bash "$MERGE_WORK/run.sh" "$MERGE_WORK"
gzip -n -c "$MERGE_WORK/out/merge-comparison.json" >raw/merge-comparison.json.gz
```

合并版的种子 42 学习对照使用提交 `059fd2f` 和 `--merge-cheap-passes`。两次实测的训练代码相同，后续提交调整了测试中的浮点 loss 容差。将合并版源码放到空目录 `MERGE_LEARN_WORK/code` 后运行。

```bash
gzip -dc raw/run-merged-learning.sh.gz >"$MERGE_LEARN_WORK/run.sh"
bash "$MERGE_LEARN_WORK/run.sh" "$MERGE_LEARN_WORK"
bash "$WORK/collect.sh" "$MERGE_LEARN_WORK" s42-ht-merged | tar -xf - -C raw
```

```bash
shasum -a 256 -c SHA256SUMS
python3 summarize.py raw --holdout ../vela_v2_time_frontier_4090/raw \
  --output /tmp/vela-multifidelity-repeats-summary.json
cmp summary.json /tmp/vela-multifidelity-repeats-summary.json
```
