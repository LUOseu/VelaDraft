# DFlash2 continuation on a single RTX 4090

Use the pinned Qwen3-VL-8B-Instruct target, the published DFlash2 step-75000
checkpoint, the prepared 64-reference split and the two external image panels.
The checkpoint SHA and panel selection are recorded in the earlier external
archive. The train rows have no decoded-image overlap with either panel.
[Target and references](../vela_v2_4090/REPRODUCE.md) · [Published DFlash2](../vela_v2_external_4090/raw/dflash2-source.json.gz) · [Panel preparation](../vela_v2_external_4090/REPRODUCE.md)

The target asset SHA256 list includes all four weight shards, the index and
the processor/tokenizer files. Verify it in the target model directory before
repeating the pilot. [Target assets](raw/target-assets.sha256.gz)

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
common=(--config "$CONFIG" --dataset-run "$PREPARED" --anchors 4 --horizon 7 --branches 2
  --teacher-mode tree --chunk-rows 64 --set algorithm.name=dflash2 --set train.lr=0.00002
  --set train.warmup_ratio=0 --set train.min_lr_ratio=1 --set train.grad_accumulation_steps=1
  --set train.optimizer_fused=true --set drafter.attention_backend=vela_attn
  --set drafter.vela_backward=kv_owner --set drafter.vela_contiguous_context=true)

vlm-dflash train-opd "${common[@]}" --checkpoint "$PUBLISHED" --run-dir "$RUNS/stage1" \
  --objective off_policy_tv --steps 64 --set train.seed=42
stage1="$RUNS/stage1/train/ckpt_final.pt"
vlm-dflash train-opd "${common[@]}" --checkpoint "$stage1" --run-dir "$RUNS/stage2_on" \
  --objective on_policy_tv --steps 256 --stop-after 64 --set train.seed=43
vlm-dflash train-opd "${common[@]}" --checkpoint "$stage1" --run-dir "$RUNS/stage2_off" \
  --objective off_policy_tv --steps 256 --stop-after 64 --set train.seed=43
budget=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["completed_update_wall_seconds"])' \
  "$RUNS/stage2_on/train/train_summary.json")
vlm-dflash train-opd "${common[@]}" --checkpoint "$stage1" --run-dir "$RUNS/stage2_off_time" \
  --objective off_policy_tv --steps 256 --time-budget-seconds "$budget" --set train.seed=43

vlm-dflash train-opd "${common[@]}" --checkpoint "$PUBLISHED" --run-dir "$RUNS/visual_edr_smoke" \
  --objective edr --steps 8 --set train.seed=42 --edr-visual-priority 1 \
  --set 'capture.visual_probe.layer_ids=[24,32]' --set capture.visual_probe.query_chunk_size=64 \
  --set capture.visual_probe.entropy_chunk_size=256

python scripts/benchmark_branch_teacher.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$stage1" --output "$RUNS/teacher-shared.json" --set algorithm.name=dflash2 \
  --device cuda:0 --limit 8 --anchors 4 --branches 4 --horizon 7 --seed 47 --warmup 1 --repeats 3 \
  --include-repeated-prefill
```

Use a fresh optimizer for each Stage 2 arm. The same reference order, anchor
seed and learning rate run through the common updates. The time budget crosses
at an optimizer boundary. It includes image preparation and target work during
updates from the existing regenerated references. Checkpoint writes, process
startup and prior reference regeneration are outside the reported update time.

```bash
for panel in allava ocrbench; do
  src="$PANELS/$panel"
  python scripts/diagnose_slot_oracle.py --config "$CONFIG" --set algorithm.name=dflash2 \
    --panel-jsonl "$src/panel.jsonl" --meta "$src/meta.json" --panel "$panel-v2-pilot" \
    --checkpoint published="$PUBLISHED" --checkpoint stage1="$stage1" \
    --checkpoint stage2_on="$RUNS/stage2_on/train/ckpt_final.pt" \
    --checkpoint stage2_off="$RUNS/stage2_off/train/ckpt_final.pt" \
    --checkpoint stage2_off_time="$RUNS/stage2_off_time/train/ckpt_final.pt" \
    --device cuda:0 --limit 16 --new-tokens 32 --anchors 4 --output "$RUNS/$panel-oracle.json"
done
src="$PANELS/ocrbench"
python scripts/benchmark_sampling.py --config "$CONFIG" --set algorithm.name=dflash2 \
  --panel-jsonl "$src/panel.jsonl" --meta "$src/meta.json" --references "$src/references.jsonl" \
  --reference-metric ocrbench-v1 --checkpoint "$RUNS/stage2_on/train/ckpt_final.pt" \
  --output "$RUNS/ocrbench-sampling.json" --device cuda:0 --limit 16 --new-tokens 32 --seeds 11 29 43
vlm-dflash export "$RUNS/stage2_on" --out-dir "$RUNS/dflash2-stage2-export"
```

Sampled verification uses the same RNG stream for target-only and speculative
decoding, with a freshly sampled target token at each serial decision and
greedy DFlash2 proposals. The acceptance length and timing cover the strict HF
comparator. The training and Oracle launch used the source digests in
`raw/source.sha256.gz`. The teacher benchmark and export used a later snapshot
with the singleton-support validation and the export provenance fields.
The sampling CLI imports `scripts/benchmark_shared_visual_generate.py`.
The original source sync missed that dependency. The retry ran only sampling
with the same checkpoint and panel and produced the archived sampling result.
The archive verifies recorded output IDs and recomputes the OCRBench reference
scores. [Initial launch](raw/run-driver.sh.gz) · [Teacher and export](raw/run-readouts.sh.gz) · [Sampling retry](raw/run-sampling.sh.gz)

```bash
cd research/vela_v2_dflash2_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-v2-dflash2-summary.json
cmp summary.json /tmp/vela-v2-dflash2-summary.json
```
