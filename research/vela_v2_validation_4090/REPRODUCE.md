# Reproducing the single-card slot and sampling pilot

Set `CONFIG`, `PREPARED`, and `RUNS` to the resolved Qwen3-VL-8B configuration, prepared image-grouped ChartQA/COCO data, and a fresh output directory. Use the 64-update off-policy TV checkpoint as `STAGE1`. Pin the target model and feature data to the original pilot. [Pilot inputs](../vela_v2_4090/REPRODUCE.md) · [Stage 1 command](../vela_v2_continuation_4090/REPRODUCE.md#matched-continuation-and-evaluation)

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

vlm-dflash train-opd --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$STAGE1" --run-dir "$RUNS/stage2" --steps 64 --anchors 4 \
  --branches 2 --horizon 7 --objective on_policy_tv --set train.lr=0.00002 \
  --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner

STAGE2="$RUNS/stage2/train/ckpt_final.pt"
python scripts/diagnose_slot_oracle.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint stage1="$STAGE1" --checkpoint stage2="$STAGE2" \
  --panel ChartQA-COCO-pilot-heldout --split val --device cuda:0 \
  --limit 16 --new-tokens 32 --anchors 4 --top-k 16 \
  --output "$RUNS/qwen3vl8b_slot_oracle.json"

python scripts/benchmark_sampling.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$STAGE2" --output "$RUNS/qwen3vl8b_sampling.json" --device cuda:0 \
  --limit 16 --new-tokens 32 --seeds 11 29 43 67 89
```

The Oracle command uses the serial target teacher by default. An external ALLaVA or OCRBench ShareGPT panel can supply `--panel-jsonl` and `--meta` with the media directory. A DFlash2 checkpoint uses its configured predecessor-conditioned selector and top-K width. To score complete benchmark responses, pass a JSONL file with `id`, `task`, and an `answers` array to the sampling CLI along with a task-appropriate output cap.

## Image-disjoint head selection

Use the original 32-image COCO and ChartQA long-answer panel for `PROBE_ROWS`. `MODEL` is the pinned Qwen3-VL-8B target and `IMAGES` holds the panel media.

```bash
python scripts/benchmark_visual_probe.py --config "$CONFIG" --model-dir "$MODEL" \
  --input "$PROBE_ROWS" --media-dir "$IMAGES" --device cuda:0 --dtype bfloat16 \
  --head-audit --layers all --reference-layers 24,32 --split-seed 42 \
  --calibration-fraction 0.5 --query-chunk-size 64 --entropy-chunk-size 256 \
  --top-k 256 --max-answer-tokens 64 --warmup 1 --repeats 3 \
  --output "$RUNS/qwen3vl8b_head_audit.json"
```

The compact archive records image and sequence hashes, candidate scores, raw KL and entropy, and all timing pairs. Per-head masses are exact FP32 arrays under `sample_0`, `sample_1`, and later input indices in the NPZ. The source JSON hash identifies the full output with original Top-K arrays.

```bash
cd research/vela_v2_validation_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-v2-validation-summary.json
cmp summary.json /tmp/vela-v2-validation-summary.json
```
