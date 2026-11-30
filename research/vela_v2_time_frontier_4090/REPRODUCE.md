# Reproducing the measured-time continuation pilot

Use the frozen Qwen3-VL-8B target, DFlash step-75000 checkpoint and prepared 64/16 split from the original pilot. Keep the same processor, weights, image files and regenerated responses in each arm. [Data provenance](../vela_v2_4090/REPRODUCE.md) · [Previous equal-step continuation](../vela_v2_continuation_4090/REPRODUCE.md)

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
common=(--config "$CONFIG" --dataset-run "$PREPARED" --steps 256 --anchors 4 \
  --horizon 7 --branches 2 --teacher-mode tree --set train.seed=42 --set train.lr=0.00002 \
  --set train.warmup_ratio=0 --set train.min_lr_ratio=1 --set train.grad_accumulation_steps=1 \
  --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner)

for method in off_policy_tv on_policy_tv edr; do
  vlm-dflash train-opd "${common[@]}" --checkpoint "$INITIAL" --run-dir "$RUNS/$method" \
    --objective "$method" --time-budget-seconds 16 --time-milestones-seconds 8 16
done

probe=(--edr-visual-priority 1 --set 'capture.visual_probe.layer_ids=[24,32]' \
  --set capture.visual_probe.query_chunk_size=64 --set capture.visual_probe.entropy_chunk_size=256)
vlm-dflash train-opd "${common[@]}" --checkpoint "$INITIAL" --run-dir "$RUNS/edr_visual" \
  --objective edr "${probe[@]}" --time-budget-seconds 16 --time-milestones-seconds 8 16
```

For the two-stage chain, first run the visual EDR command with budget and milestone 8 seconds. Start on-policy TV from its final checkpoint with the remaining budget, subtracting Stage 1's actual `completed_update_wall_seconds` from 16. Set the only Stage 2 milestone to that remaining time. The archive records the original published checksum, the Stage 1 output digest and the recorded Stage 2 parent digest.

Make an evaluation run directory with the pinned config, contract and prepared `data` directory. Link the published starting checkpoint and each actual numbered milestone under `train/`, using distinct aliases. Record each alias, checksum, stop step and achieved time. Evaluate the same 16 images and 32-token cap with `vlm-dflash eval ... --verification sequential --parallel-diagnostic 0 --record-acceptance-events`. [Measured alias map](raw/frontier-checkpoints.json.gz)

Use the published-weight eval record to attach the exact `target_tokens` to each data row in `regen.answer_ids`. Run `scripts/benchmark_visual_probe.py` on that JSONL and the same media directory with `--layers 24,32 --query-chunk-size 64 --entropy-chunk-size 256 --top-k 16 --max-answer-tokens 32 --warmup 1 --repeats 1`. The image prompt token digest and all forced answer IDs must agree with the eval JSONL for Q4 analysis.

## Actual multifidelity updates

Use the frozen feature store and the same published starting weight for each arm. Train each arm with a fresh optimizer. Link each resulting `ckpt_final.pt` into the same greedy evaluation setup and keep the existing Q4 labels from the common target continuation.

```bash
for arm in full cheap ht; do
  python scripts/train_multifidelity_control.py --config "$CONFIG" --features "$FEATURES" \
    --contract "$CONTRACT" --checkpoint "$INITIAL" --out "$RUNS/control-$arm" --arm "$arm" \
    --active-seconds 16 --updates 256 --lr 0.00002 --seed 42 --draw-seed 101 \
    --image-fraction .5 --anchor-fraction .5 --host-threads 4 \
    --set train.micro_batch_size=2 --set train.grad_accumulation_steps=1 --set drafter.num_anchors=16 \
    --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner \
    --set drafter.ce_backward=inplace --set drafter.ce_chunk_size=128
done
```

The active clock includes synchronized feature loading, collation, transfer, anchor selection and updates from the existing feature store. The result also records the loop wall clock, which includes reporting and optimizer moment diagnostics. The cohort metrics use all trainable coordinates.

## MMFlash image-loss port

The training driver moves the author paper's image loss to the same Qwen3-VL model, checkpoint and pilot responses. The `chain` arm keeps the detached survival weight and shares the measured paired preparation. The `mmflash` arm also uses visual grounding. `--charge-preparation` adds that one-time cost to milestone and budget accounting. [Author method](https://arxiv.org/html/2611.18482v1#S4.SS2)

```bash
for arm in chain mmflash; do
  python scripts/train_mmflash_image.py --config "$CONFIG" --dataset-run "$PREPARED" \
    --checkpoint "$INITIAL" --run-dir "$RUNS/$arm" --steps 256 --anchors 4 --horizon 7 --arm "$arm" \
    --time-budget-seconds 16 --time-milestones-seconds 8 16 --charge-preparation \
    --set train.seed=42 --set train.lr=0.00002 --set train.warmup_ratio=0 --set train.min_lr_ratio=1 \
    --set train.grad_accumulation_steps=1 --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner
done
```

Evaluate the corresponding recorded milestone aliases using the same 16-image, 32-token strict sequential command. Teacher preparation logs preserve the matched response IDs, KL, entropy, grounding and phase timing for each sample.

```bash
cd research/vela_v2_time_frontier_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-v2-time-frontier-summary.json
cmp summary.json /tmp/vela-v2-time-frontier-summary.json
```
