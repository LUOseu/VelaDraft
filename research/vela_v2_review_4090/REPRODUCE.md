# 复现 4090 评审对照

使用同一份 Qwen3-VL-8B 目标生成的 ChartQA 和 COCO 离线特征，以及 DFlash 第 75,000 步发布权重。训练计量使用 PyTorch 2.8.0+cu128，CUDA 三段注意力计量使用 Triton 3.4.0。运行源自 `review/vela-v2-training-perf` 工作树，训练记录的源码摘要覆盖整个 `vlm_dflash` 包。特征和 checkpoint 摘要记录在运行结果中。 [面板准备](../vela_v2_4090/REPRODUCE.md) · [训练配置](training_summary.json)

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for entry in baseline-a:false deferred-a:true deferred-b:true baseline-b:false; do
  python scripts/benchmark_v2_training.py --config "$CONFIG" \
    --features "$PREPARED/features" --contract "$PREPARED/contract.json" \
    --checkpoint "$INITIAL" --out "$RESULTS/${entry%:*}" --seed 42 \
    --warmup 4 --updates 12 --profile-optimizer \
    --set train.micro_batch_size=8 --set train.grad_accumulation_steps=2 \
    --set train.optimizer_fused=true --set train.offline_feature_mmap=true \
    --set train.num_workers=0 --set train.pin_memory=false --set train.non_blocking=false \
    --set train.defer_step_metrics="${entry#*:}" --set drafter.attention_backend=flex_attention \
    --set drafter.anchor_layout=compact --set drafter.ce_backward=inplace --set drafter.ce_chunk_size=512
done
```

三段注意力固定 BF16、Q/KV 头数 32/8、头维 128、48 个锚点、块长 8、额外 256 个文本位置。路由使用固定 Top‑256。每个配置先单独编译和比对，再轮换顺序做 4 次预热和 12 次实测。CUDA 事件分别计时前向和反向，另记录含掩码准备的算子时间。 [分块 CLI](benchmark_forward_tiles.py)

```bash
python research/vela_v2_review_4090/benchmark_forward_tiles.py \
  --out "$RESULTS/forward_tiles.json"

python research/vela_v2_review_4090/benchmark_forward_tiles.py \
  --layouts exact --backward-mode kv_owner --visual-lengths 4096 16384 \
  --tiles 32,64,4,1 32,64,4,2 32,64,8,1 64,32,8,1 64,64,8,1 \
  --out "$RESULTS/forward_tiles_owner.json"

cd research/vela_v2_review_4090
shasum -a 256 -c SHA256SUMS
python summarize_training.py raw --output /tmp/vela-review-training.json
cmp training_summary.json /tmp/vela-review-training.json
```
