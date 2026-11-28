# Reproducing the VelaDraft V2 single-GPU pilot

The source checkpoint is the step-75000 DFlash training checkpoint in `khazic/veladraft-qwen3vl8b-200k-dflash`. `raw/provenance.json.gz` records the checkpoint hash, the Qwen3-VL-8B target shards, software versions, pool identifiers, image digests, and the train/validation split. The pilot used 46 distinct ChartQA training images and 48 COCO 2017 training images. The image-grouped split selected 64 for training and 16 for validation. The additional probe panel uses 16 TextVQA and 16 DocVQA held-out images with fixed answer tokens. The per-image probe reports retain the questions, token IDs, image digests and complete paired measurements.

Use the archived real-training configuration as the starting point. Set local model, corpus, image and output paths, and choose a new directory for each run. The image bounds recorded by the published checkpoint are 65,536 and 1,048,576 pixels.

```bash
python scripts/prepare_data.py --config CONFIG --run-dir PILOT
python scripts/generate_target_data.py --config CONFIG --run-dir PILOT
python scripts/capture_features.py --config CONFIG --run-dir PILOT \
  --set 'capture.visual_probe.layer_ids=[24,32]' --set capture.visual_probe.top_k=256 \
  --set capture.visual_probe.query_chunk_size=8
python scripts/benchmark_v2_training.py --config CONFIG --contract PILOT/contract.json \
  --features PILOT/features --checkpoint CHECKPOINT --out RESULTS/reference \
  --warmup 12 --updates 32 --seed 42
```

Use the run-specific overrides in the archived JSON for each arm. Each of the three complete-update repetitions is a fresh process. The same example order, optimizer geometry, training seed and starting weights are used throughout. The timed windows include loading and collating features, H2D, forward, backward, clipping and FP32 AdamW. The learning rate is zero in timing and gradient ablations. The separate normal-CLI checkpoint/restart test uses a positive learning rate and random initialization.

The attention sweep has 48 sorted valid anchors, eight tokens per block, 32 query heads, eight KV heads, head dimension 128, BF16 and 256 text positions. Set `--context` to the total number of visual and text positions and `--visual-fraction` to their visual fraction. For the pinned external arm, check out vllm-project/speculators commit `a6578f87a5dd5587a2c620d61863aa54063fd47f` and pass `--speculators-root`. Preserve both forward and backward and the model-consumed output layout. The routed ablation compares the same restricted visual membership across implementations. Its synthetic routing pattern measures the operator, separate from teacher statistics and drafter quality.

```bash
python scripts/benchmark_tri_attention.py --device cuda:0 --dtype bfloat16 \
  --context 1280 --visual-fraction .8 --anchors 48 --block-size 8 \
  --heads 32 --kv-heads 8 --head-dim 128 --packed-docs 1 --image-spans 1 \
  --arms dense flex speculators tri tri_owner --speculators-root SPECULATORS \
  --warmup 5 --repeats 15 --out RESULTS/exact_v1024.json
python scripts/benchmark_visual_probe.py --config CONFIG --model-dir TARGET \
  --input PROBE_ROWS --media-dir IMAGES --device cuda:0 --dtype bfloat16 \
  --layers 24,32 --top-k 256 --query-chunk-size 8 --max-answer-tokens 64 \
  --warmup 1 --repeats 3 --output RESULTS/probe.json
python research/vela_v2_4090/summarize.py research/vela_v2_4090/raw --out summary.json
```

For the head-only ablation, run `scripts/benchmark_v2_scoring.py` on the same config, store and checkpoint with six batches, one warmup, three repeats, seed 42 and chunk size 128. For the multi-fidelity diagnostic, use `scripts/benchmark_multifidelity_control.py` with eight measured batches, one warmup, draw seeds 101 and 211, and image/anchor fractions 0.5. Logs include realized inclusion probabilities and all cheap and correction passes. The synchronization and resident-state scopes differ across the head-only, gradient-control and production-loop measurements. Each comparison is made within its own harness.


The compressed source deltas in `raw/` take the implementation commit `de6123a` to the code captured on the GPU host for the corresponding run. `src` covers the initial full-update matrix, `final-code` the dynamic-shape kernels and real CLI resume, `validation-v2` the image/text probe and fixed-weight ablations, and `layout-run` the separate logical-16 grouping diagnostic. Source hashes inside the result files identify individual measurements. Compressed JSONL files retain per-update or per-repeat observations.
