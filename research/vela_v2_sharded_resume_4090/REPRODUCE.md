# 复现视觉分片优化器状态恢复

Linux 故障注入使用提交 `f605fa0`、PyTorch 2.8.0+cu128 和一张 RTX 4090。CUDA 输入是具有 33,792 个视觉行的小型合成草稿。两 rank 的离线恢复对照使用仓库内小型捕获 fixture。运行脚本读取 `VELA_ASSET_ROOT` 下现有 Python 环境和 GPU 锁。

```bash
mkdir -p "$WORK/code" "$WORK/out"
git archive f605fa0 vlm_dflash scripts tests pyproject.toml \
  research/vela_v2_sharded_resume_4090/verify_recovery.py | tar -xf - -C "$WORK/code"
gzip -dc raw/run.sh.gz >"$WORK/run.sh"
bash "$WORK/run.sh" "$WORK"
```

脚本跑连续六步、在第 4 步临时写入中退出、从第 2 步继续到第 6 步。检查器逐项比较模型、优化器、训练 plan、游标、RNG 和 loss 历史。为只复算归档结果，从当前报告目录执行。

```bash
shasum -a 256 -c SHA256SUMS
record=$(mktemp -d)
for label in uninterrupted interrupted resumed; do
  mkdir -p "$record/$label"
  gzip -dc "raw/$label-state.pt.gz" >"$record/$label/train_state.pt"
done
gzip -dc raw/interrupted-partial.gz >"$record/interrupted/.train_state.pt.archived.partial"
gzip -dc raw/resumed-summary.json.gz >"$record/resumed/train_summary.json"
python3 verify_recovery.py "$record" >"$record/recomputed.json"
gzip -dc raw/recovery.json.gz >"$record/expected.json"
cmp "$record/recomputed.json" "$record/expected.json"
```
