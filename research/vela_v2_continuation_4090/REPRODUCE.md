# Reproducing the VelaDraft V2 continuation

Use the existing Qwen3-VL-8B target, prepared run and DFlash step-75000 checkpoint from the first single-card campaign. The archived data identifies the exact model shards, feature layouts, prepared references, and image-grouped 64/16 split. Use fresh output paths for each experiment. [Base setup](../vela_v2_4090/REPRODUCE.md) · [Model and source hashes](raw/continuation_provenance.json.gz)

Set `CONFIG` to the base configuration file, `PREPARED` to the prepared run directory, `INITIAL` to the DFlash training checkpoint, and `RESULTS` and `RUNS` to output directories. Use Bash for the command blocks below.

## Shared-prefix teachers

```bash
python scripts/benchmark_branch_teacher.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$INITIAL" --output "$RESULTS/teacher_bf16.json" --limit 16 \
  --anchors 4 --branches 4 --horizon 7 --warmup 1 --repeats 3
python scripts/benchmark_branch_teacher.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$INITIAL" --output "$RESULTS/teacher_fp32.json" --set target.dtype=float32 \
  --limit 5 --anchors 2 --branches 2 --horizon 5 --warmup 1 --repeats 2

python scripts/benchmark_gdn_branch_replay.py --model-dir "$QWEN35_SMALL" \
  --dataset-run "$PREPARED" --output "$RESULTS/gdn_bf16.json" \
  --limit 8 --width 7 --branches 4 --repeats 3
python scripts/benchmark_gdn_branch_replay.py --model-dir "$QWEN35_SMALL" \
  --dataset-run "$PREPARED" --output "$RESULTS/gdn_fp32.json" \
  --limit 4 --width 7 --branches 4 --repeats 2 --dtype float32
```

`QWEN35_SMALL` is the released Qwen3.5-0.8B model. Its ModelScope revision and the hash of each weight/config file are in the provenance archive. The GDN branches come from fixed reference-position distributions of that verifier. Both teacher benchmarks report the cached timings and compare the output with an independent full forward using the same argmax rule for all arms.

## Matched continuation and evaluation

```bash
for arm in on_policy_tv off_policy_tv edr edr_visual; do
  objective=$arm
  visual=()
  if [[ $arm == edr_visual ]]; then
    objective=edr
    visual=(--edr-visual-priority 1.0)
  fi
  vlm-dflash train-opd --config "$CONFIG" --dataset-run "$PREPARED" --checkpoint "$INITIAL" \
    --run-dir "$RUNS/readout-$arm" --steps 64 --horizon 7 --anchors 4 --branches 2 \
    --objective "$objective" --teacher-mode tree --set train.seed=42 --set train.lr=0.00002 \
    --set drafter.attention_backend=vela_attn --set drafter.vela_backward=kv_owner \
    --set 'capture.visual_probe.layer_ids=[24,32]' --set capture.visual_probe.top_k=32 \
    --set capture.visual_probe.query_chunk_size=8 "${visual[@]}"
done

base="$RUNS/readout-on_policy_tv"
ln -s "$(cd "$PREPARED" && pwd)/data" "$base/data"
for arm in off_policy_tv edr edr_visual; do
  ln -s "$(cd "$RUNS/readout-$arm" && pwd)/train/ckpt_final.pt" "$base/train/ckpt_$arm.pt"
done
vlm-dflash eval "$base" --num-prompts 16 --max-new-tokens 32 --verification sequential \
  --parallel-diagnostic 0 \
  --checkpoints ckpt_init.pt,ckpt_final.pt,ckpt_off_policy_tv.pt,ckpt_edr.pt,ckpt_edr_visual.pt \
  --tag readout64
```

Use the base run's unmodified evaluation verifier backend for greedy parity. The four training arms use one reference per update, identical initialization, 2e-5 initial learning rate, and the same reference order. The archived config contains the exact settings and paths from the instance. Provenance records both the config file hash and the canonical JSON hash stored by the trainer. The earlier diagnostic uses 24 updates for the two TV arms, eight for EDR and four for visual-priority EDR. For resume-equivalence, use a four-step horizon, stop at step two with `--stop-after 2`, and reissue the command with `--resume`. Compare the final weights and full loss sequence against a continuous four-step run. [Resolved 64-update config](raw/matched_update_config.json.gz)

## Matched visual budgets

Prepare a separate feature store by using `val.jsonl` as the new run's `data/data.jsonl`. Keep the media directory referenced by `data/meta.json` available in the new run. Regenerate target answers with the ordinary greedy protocol and a 64-token cap.

```bash
mkdir -p "$ROUTING_RUN/data"
cp "$PREPARED/data/val.jsonl" "$ROUTING_RUN/data/data.jsonl"
cp "$PREPARED/data/meta.json" "$ROUTING_RUN/data/meta.json"
ln -s "$(cd "$PREPARED" && pwd)/data/images" "$ROUTING_RUN/data/images"
python scripts/generate_target_data.py --config "$CONFIG" --run-dir "$ROUTING_RUN" \
  --set regen.max_new_tokens=64
python scripts/capture_features.py --config "$CONFIG" --run-dir "$ROUTING_RUN" \
  --set 'capture.visual_probe.layer_ids=[24,32]' --set capture.visual_probe.top_k=256 \
  --set capture.visual_probe.query_chunk_size=8
python scripts/benchmark_visual_routing_readout.py --config "$CONFIG" \
  --contract "$ROUTING_RUN/contract.json" --features "$ROUTING_RUN/features" \
  --checkpoint "$INITIAL" --out "$RESULTS/visual_routing_readout.json" \
  --split-label original_validation --limit 16 --k 16 32 64 128 --sink-tokens 4 \
  --max-anchors 32 --warmup 1 --repeats 3
```

Within each sample the script freezes the same reference and anchor draw across arms. Top-K and uniform sampling use the same count and sink IDs at each anchor. The reported prefix excludes the known anchor and the verifier's bonus.

## KV pages, verification width, and visual sharding

```bash
python -m vlm_dflash.serving.shared_visual_proposer --config "$CONFIG" \
  --checkpoint "$INITIAL" --dataset-run "$PREPARED" --limit 8 --visual-limit 128 \
  --warmup 2 --repeats 5 --output "$RESULTS/hf_kv.json"
for batch in 1 8 16 32 64; do
  python scripts/benchmark_shared_visual_kv.py --mode uniform_flash --batch-size "$batch" \
    --queries 8 --heads 32 --kv-heads 8 --head-dim 128 --pages 2048 --page-size 16 \
    --slots 128 --local-length 256 --warmup 5 --repeats 30 --out "$RESULTS/graph_b$batch.json"
done
python scripts/benchmark_adaptive_verification.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$INITIAL" --output "$RESULTS/adaptive.json" --calibration 12 --profile-images 5 \
  --limit 16 --new-tokens 32
python scripts/benchmark_visual_sharding.py --lengths 2048 8192 32768 \
  --warmup 2 --repeats 7 --out "$RESULTS/visual_sharding_gloo.json"
```

## Recompute the archived measurements

```bash
cd research/vela_v2_continuation_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --out /tmp/veladraft-continuation-summary.json
cmp summary.json /tmp/veladraft-continuation-summary.json
```
