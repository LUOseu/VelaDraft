# DSpark continuation on one RTX 4090

Use Qwen3-VL-8B-Instruct and the same 64 regenerated training references as the
DFlash2 pilot. The published DSpark checkpoint is step 75,000 with a vanilla
rank-256 Markov head, a confidence head, and eight proposal slots.
[Target assets](../vela_v2_dflash2_4090/raw/target-assets.sha256.gz) · [Published weight](raw/published-source.json.gz) · [Reference setup](../vela_v2_4090/REPRODUCE.md)

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
common=(--config "$CONFIG" --dataset-run "$PREPARED" --anchors 4 --branches 2 --teacher-mode tree
  --chunk-rows 64 --set algorithm.name=dspark --set algorithm.dspark.confidence_head_alpha=1
  --set train.lr=0.00002 --set train.warmup_ratio=0 --set train.min_lr_ratio=1
  --set train.grad_accumulation_steps=1 --set train.optimizer_fused=true
  --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner
  --set drafter.vela_contiguous_context=true)

vlm-dflash train-opd "${common[@]}" --checkpoint "$PUBLISHED" --run-dir "$RUNS/stage1" \
  --objective off_policy_tv --steps 64 --set train.seed=42
stage1="$RUNS/stage1/train/ckpt_final.pt"
vlm-dflash train-opd "${common[@]}" --checkpoint "$stage1" --run-dir "$RUNS/stage2_on" \
  --objective on_policy_tv --steps 256 --stop-after 64 --set train.seed=43
budget=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["completed_update_wall_seconds"])' \
  "$RUNS/stage2_on/train/train_summary.json")
vlm-dflash train-opd "${common[@]}" --checkpoint "$stage1" --run-dir "$RUNS/stage2_off_time" \
  --objective off_policy_tv --steps 256 --time-budget-seconds "$budget" --set train.seed=43

vlm-dflash train-opd "${common[@]}" --checkpoint "$PUBLISHED" --run-dir "$RUNS/visual_edr_smoke" \
  --objective edr --steps 8 --set train.seed=42 --edr-visual-priority 1 \
  --set 'capture.visual_probe.layer_ids=[24,32]' --set capture.visual_probe.query_chunk_size=64 \
  --set capture.visual_probe.entropy_chunk_size=256
```

Each arm starts a fresh optimizer. The checkpoint provides the full eight-slot
training horizon. The time budget counts synchronized updates and crosses at
an update boundary. Reference regeneration and writes to disk are separate.

```bash
python scripts/benchmark_branch_teacher.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$stage1" --output "$RUNS/teacher-shared.json" --set algorithm.name=dspark \
  --device cuda:0 --limit 8 --anchors 4 --branches 4 --horizon 8 --seed 47 --warmup 1 --repeats 3 \
  --include-repeated-prefill

for panel in allava ocrbench; do
  src="$PANELS/$panel"
  python scripts/diagnose_slot_oracle.py --config "$CONFIG" --set algorithm.name=dspark \
    --panel-jsonl "$src/panel.jsonl" --meta "$src/meta.json" --panel "$panel-v2-pilot" \
    --checkpoint published="$PUBLISHED" --checkpoint stage1="$stage1" \
    --checkpoint stage2_on="$RUNS/stage2_on/train/ckpt_final.pt" \
    --checkpoint stage2_off_time="$RUNS/stage2_off_time/train/ckpt_final.pt" \
    --device cuda:0 --limit 16 --new-tokens 32 --anchors 4 --output "$RUNS/$panel-oracle.json"
done

src="$PANELS/ocrbench"
python scripts/benchmark_sampling.py --config "$CONFIG" --set algorithm.name=dspark \
  --panel-jsonl "$src/panel.jsonl" --meta "$src/meta.json" --references "$src/references.jsonl" \
  --reference-metric ocrbench-v1 --checkpoint "$RUNS/stage2_on/train/ckpt_final.pt" \
  --output "$RUNS/ocrbench-sampling.json" --device cuda:0 --limit 16 --new-tokens 32 --seeds 11 29 43
vlm-dflash export "$RUNS/stage2_on" --out-dir "$RUNS/dspark-stage2-export"
```

The paired teacher experiment scores the same sampled paths in the three
modes. The repeated-prefill arm runs vision independently for every branch.
A generated image or video control ID is consumed by the native text decoder
after that branch's own prefill. The archive counts those paths explicitly.
Run the benchmark in a fresh output file for the repeat.

For Q4, build an evaluation directory with the Stage 1 config and target
contract, the original prepared validation directory as `data`, and the
five checkpoint aliases shown below in `train`. Use the original image and
no-image KL labels from the prior holdout. The summarizer checks the prompt
token digest and every target answer ID before joining a row.
[Paired KL labels and procedure](../vela_v2_time_frontier_4090/REPRODUCE.md)

```bash
vlm-dflash eval "$EVAL_RUN" --num-prompts 16 --max-new-tokens 32 \
  --checkpoints ckpt_published.pt,ckpt_stage1.pt,ckpt_stage2_off_time.pt,ckpt_stage2_on.pt,ckpt_visual_edr_smoke.pt \
  --verification sequential --parallel-diagnostic 0 --record-acceptance-events --tag dspark-q4

cd research/vela_v2_dspark_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-v2-dspark-summary.json
cmp summary.json /tmp/vela-v2-dspark-summary.json
```

The raw archive includes the exact commands and the source hashes at launch.
The second source snapshot adds the independent native text path for generated
media control IDs and the eighth-slot aggregation in the standard eval command.
[GPU training and Oracle launch](raw/run-driver.sh.gz) · [Q4 and GPU tests](raw/run-readouts.sh.gz)
