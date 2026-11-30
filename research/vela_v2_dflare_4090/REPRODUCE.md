# DFlare continuation and checkpoint I/O on one RTX 4090

Use Qwen3-VL-8B-Instruct, the DFlare step-75000 checkpoint, and the
same 64 regenerated references as the previous Drafter pilots. The released
checkpoint consumes target layers 1, 17 and 33, with separate target K/V
projections and trainable layer fusion. Compare the initial registry digest
before loading the weight file. [Published weight](raw/published-source.json.gz) · [Target assets](../vela_v2_dflash2_4090/raw/target-assets.sha256.gz) · [Training split](../vela_v2_4090/REPRODUCE.md)

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
common=(--config "$CONFIG" --dataset-run "$PREPARED" --anchors 4 --branches 2 --teacher-mode tree --chunk-rows 64
  --set algorithm.name=dflare --set 'algorithm.dflare.context_layer_ids=[1,17,33]'
  --set train.lr=0.00002 --set train.warmup_ratio=0 --set train.min_lr_ratio=1
  --set train.grad_accumulation_steps=1 --set train.optimizer_fused=true
  --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner
  --set drafter.vela_contiguous_context=true)

vlm-dflash train-opd "${common[@]}" --checkpoint "$PUBLISHED" --run-dir "$RUNS/stage1" \
  --save-weights-only --objective off_policy_tv --steps 64 --set train.seed=42
stage1="$RUNS/stage1/train/ckpt_final.pt"
vlm-dflash train-opd "${common[@]}" --checkpoint "$stage1" --run-dir "$RUNS/stage2_on" \
  --save-weights-only --objective on_policy_tv --steps 256 --stop-after 64 --set train.seed=43
budget=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["completed_update_wall_seconds"])' \
  "$RUNS/stage2_on/train/train_summary.json")
vlm-dflash train-opd "${common[@]}" --checkpoint "$stage1" --run-dir "$RUNS/stage2_off_time" \
  --save-weights-only --objective off_policy_tv --steps 256 --time-budget-seconds "$budget" --set train.seed=43

edr=(--save-weights-only --objective edr --steps 256 --time-budget-seconds 12 --set train.seed=42
  --set 'capture.visual_probe.layer_ids=[24,32]' --set capture.visual_probe.query_chunk_size=64
  --set capture.visual_probe.entropy_chunk_size=256)
vlm-dflash train-opd "${common[@]}" --checkpoint "$PUBLISHED" --run-dir "$RUNS/edr" "${edr[@]}"
vlm-dflash train-opd "${common[@]}" --checkpoint "$PUBLISHED" --run-dir "$RUNS/edr_visual" "${edr[@]}" --edr-visual-priority 1
```

Each arm starts a fresh optimizer. Update time includes image preparation,
frozen teacher, draft forward and backward, and AdamW. The clock stops at
complete updates. The training summary records fusion probabilities as used
by the forward and separately records FP32 logits from the optimizer.

```bash
for name in teacher-shared teacher-shared-repeat; do
  python scripts/benchmark_branch_teacher.py --config "$CONFIG" --dataset-run "$PREPARED" \
    --checkpoint "$stage1" --output "$RUNS/$name.json" --set algorithm.name=dflare \
    --device cuda:0 --limit 8 --anchors 4 --branches 4 --horizon 7 --seed 47 --warmup 1 --repeats 3 \
    --include-repeated-prefill
done
for panel in allava ocrbench; do
  src="$PANELS/$panel"
  python scripts/diagnose_slot_oracle.py --config "$CONFIG" --set algorithm.name=dflare \
    --panel-jsonl "$src/panel.jsonl" --meta "$src/meta.json" --panel "$panel-v2-pilot" \
    --checkpoint published="$PUBLISHED" --checkpoint stage1="$stage1" \
    --checkpoint stage2_on="$RUNS/stage2_on/train/ckpt_final.pt" \
    --checkpoint stage2_off_time="$RUNS/stage2_off_time/train/ckpt_final.pt" \
    --device cuda:0 --limit 16 --new-tokens 32 --anchors 4 --output "$RUNS/$panel-oracle.json"
done
src="$PANELS/ocrbench"
python scripts/benchmark_sampling.py --config "$CONFIG" --set algorithm.name=dflare \
  --panel-jsonl "$src/panel.jsonl" --meta "$src/meta.json" --references "$src/references.jsonl" \
  --reference-metric ocrbench-v1 --checkpoint "$RUNS/stage2_on/train/ckpt_final.pt" \
  --output "$RUNS/ocrbench-sampling.json" --device cuda:0 --limit 16 --new-tokens 32 --seeds 11 29 43
vlm-dflash export "$RUNS/stage2_on" --out-dir "$RUNS/dflare-stage2-export"
```

For Q4, create an evaluation directory with Stage 1's config and contract,
the prepared validation split as `data`, and the six checkpoint aliases below
as `train`. Preserve the measured input token hashes and the reference token
IDs when joining each verifier round to the existing full-vocabulary KL.
[Visual-dependence labels](../vela_v2_time_frontier_4090/REPRODUCE.md)

```bash
vlm-dflash eval "$EVAL_RUN" --num-prompts 16 --max-new-tokens 32 \
  --checkpoints ckpt_published.pt,ckpt_stage1.pt,ckpt_stage2_off_time.pt,ckpt_stage2_on.pt,ckpt_edr.pt,ckpt_edr_visual.pt \
  --verification sequential --parallel-diagnostic 0 --record-acceptance-events --tag dflare-q4
```

## Checkpoint pilot

Run seed 44 with the same `common` options, the published checkpoint,
`--objective on_policy_tv` and `--steps 12`. Use the default resumable policy
with `--stop-after 4` and then `--resume --stop-after 8`. For a fresh directory,
use `--save-weights-only --stop-after 8`. The paired wrapper times the production
serializer and the atomic rename. It records the FP32 master/optimizer state
file separately from evaluation weights. In the temporary pilot directory,
the initial and paused weights copies are recoverable from the published
checkpoint and the verified step-four resume state. The run script releases
the copies to make room for the atomic state replacement.
[Exact pilot and verification commands](raw/run-checkpoint.sh.gz) · [Serialization meter](raw/checkpoint-meter.py.gz)

```bash
cd research/vela_v2_dflare_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-v2-dflare-summary.json
cmp summary.json /tmp/vela-v2-dflare-summary.json
```
