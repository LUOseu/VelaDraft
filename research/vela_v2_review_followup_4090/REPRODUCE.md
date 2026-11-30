# 复现单卡整步复测

在 `review/vela-v2-perf` 的 `83dcd06` 运行 `scripts/benchmark_v2_training.py`。按原短图实验准备 `CONFIG`、`FEATURES`、`CONTRACT` 和发布权重 `INITIAL`。视频臂使用相同配置、契约和权重，将 `VIDEO_FEATURES` 指向 67,584 个视频 token 的捕获目录。 [短图输入准备](../vela_v2_4090/REPRODUCE.md) · [视频输入准备](../vela_v2_long_capture_4090/REPRODUCE.md)

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false

bench() {
  label=$1
  store=$2
  shift 2
  TIMEFORMAT=%R
  { time python scripts/benchmark_v2_training.py --config "$CONFIG" \
    --features "$store" --contract "$CONTRACT" --checkpoint "$INITIAL" \
    --out "$RESULTS/$label" --seed 42 --profile-optimizer \
    --set train.optimizer_fused=true --set train.offline_feature_mmap=true \
    --set train.num_workers=0 --set train.pin_memory=false --set train.non_blocking=false \
    --set drafter.anchor_layout=compact --set drafter.ce_backward=inplace \
    --set drafter.ce_chunk_size=512 "$@" > "$RESULTS/$label.log" 2>&1; } \
    2> "$RESULTS/$label.wall"
}

for arm in eager-a stacked-a stacked-b eager-b; do
  enabled=false
  if [[ "$arm" == stacked-* ]]; then enabled=true; fi
  bench "$arm" "$FEATURES" --warmup 4 --updates 12 \
    --set train.micro_batch_size=8 --set train.grad_accumulation_steps=2 \
    --set drafter.attention_backend=flex_attention \
    --set train.defer_step_metrics="$enabled" --set train.compile_draft_layers="$enabled"
done

for arm in flex-a vela-a vela-b flex-b; do
  attention=(--set drafter.attention_backend=flex_attention)
  if [[ "$arm" == vela-* ]]; then
    attention=(--set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner
      --set drafter.vela_grouped_forward=true --set drafter.vela_contiguous_context=true)
  fi
  bench "$arm" "$VIDEO_FEATURES" --warmup 2 --updates 6 \
    --set train.micro_batch_size=1 --set train.grad_accumulation_steps=1 \
    --set drafter.num_anchors=16 --set train.defer_step_metrics=true \
    --set train.compile_draft_layers=false "${attention[@]}"
done
```

运行前创建 `RESULTS` 目录。每臂使用独立进程。短图的两种执行路径都复用主机现有的 Inductor 缓存目录。CUDA 事件仅测 FP32 master 优化器阶段，同步 wall 窗口包含数据准备、H2D、前反向和优化器。外部进程计时涵盖 warmup、特征与权重加载及结果摘要。两个试验都将学习率设为 0。 [主机命令与开关](raw/stack/run-stack.sh.gz) · [视频主机命令](raw/video/run-video.sh.gz)

```bash
cd research/vela_v2_review_followup_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-review-followup.json
cmp summary.json /tmp/vela-review-followup.json
```
