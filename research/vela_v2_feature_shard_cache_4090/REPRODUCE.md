# 复现 mmap 分片缓存对照

使用 `edd79bc7db82d845da0faaf312690c4725330f02` 和 Qwen3-VL-8B 的 DFlash 发布权重。输入为之前训练执行对照的 64 条 ChartQA/COCO 特征，共 16 个 ZIP 存储格式的分片。两臂共享已预热的 PyTorch Inductor 和 Triton 编译缓存，Linux 进程峰值 RSS 由 `resource.getrusage` 记录。 [输入准备](../vela_v2_4090/REPRODUCE.md) · [编译缓存准备](../vela_v2_review_followup_4090/compile64/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export TORCHINDUCTOR_CACHE_DIR=/path/to/warmed-inductor-cache
export TRITON_CACHE_DIR=/path/to/warmed-triton-cache
export RESULTS=/path/to/fresh-experiment-directory
mkdir -p "$RESULTS/code"
git archive edd79bc7db82d845da0faaf312690c4725330f02 \
  scripts/benchmark_v2_training.py vlm_dflash pyproject.toml \
  research/vela_v2_feature_shard_cache_4090/run.sh | tar -xf - -C "$RESULTS/code"
bash "$RESULTS/code/research/vela_v2_feature_shard_cache_4090/run.sh" "$RESULTS"
```

四个独立进程按 1、16、16、1 个分片的容量运行。每进程预热 2 步，再同步测量 8 步。取数时间来自训练主线程，分片计数来自整个进程的训练阶段，包括预热。脚本核对相同权重、特征、训练配置、每步指标和实际工作量。

```bash
cd research/vela_v2_feature_shard_cache_4090
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-feature-shard-cache-summary.json
cmp summary.json /tmp/vela-feature-shard-cache-summary.json
```
