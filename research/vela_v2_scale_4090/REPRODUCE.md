# Reproducing the VelaDraft V2 optimization review

Set `CONFIG`, `PREPARED`, `TARGET`, `INITIAL`, and `RESULTS` to the resolved config, prepared run, target model, step-75000 DFlash checkpoint and fresh output directory. Use the canonical ChartQA/COCO split from the initial pilot. The benchmark overrides the learning rate to zero for whole-update timing. [Input preparation](../vela_v2_4090/REPRODUCE.md) · [Exact measured config and timings](raw/opt_mmap_ce512.json.gz)

## Complete optimizer windows

The geometry sweep has arms `2×1`, `2×8`, `4×4`, `8×2`, `16×1`, `8×8`, and `16×8`. The four equal-effective-batch arms warm up for 2 updates and measure 8. The two largest effective batches warm up for 2 and measure 4. The original `2×1` arm warms up for 12 and measures 32. Those arms used the prior code at `d7c4442`, Flex attention, compact anchors and in-place CE 128.

For the fixed 8×2 phase comparison, set the CPU thread count and use the same command for each arm. The old-copy and fused arms both keep FP32 masters.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

bench_update() {
  arm=$1
  shift
  python scripts/benchmark_v2_training.py --config "$CONFIG" \
    --contract "$PREPARED/contract.json" --features "$PREPARED/features" \
    --checkpoint "$INITIAL" --out "$RESULTS/$arm" --warmup 4 --updates 8 \
    --profile-optimizer --set train.micro_batch_size=8 --set train.grad_accumulation_steps=2 \
    --set drafter.anchor_layout=compact --set drafter.ce_backward=inplace \
    --set drafter.ce_chunk_size=128 "$@"
}

bench_update opt_base
bench_update opt_fused --set train.optimizer_fused=true
bench_update opt_foreach_copy --set train.master_copy_foreach=true
bench_update opt_both --set train.optimizer_fused=true --set train.master_copy_foreach=true
bench_update opt_ce512 --set train.optimizer_fused=true --set drafter.ce_chunk_size=512
bench_update opt_ce1024 --set train.optimizer_fused=true --set drafter.ce_chunk_size=1024
bench_update opt_worker2_ce512 --set train.optimizer_fused=true --set drafter.ce_chunk_size=512 \
  --set train.num_workers=2 --set train.pin_memory=true --set train.non_blocking=true
bench_update opt_mmap_ce512 --set train.optimizer_fused=true --set drafter.ce_chunk_size=512 \
  --set train.offline_feature_mmap=true
```

Use fresh processes for independent repeats. The two baseline windows and the two worker windows are pooled by the sum of effective positions divided by the sum of synchronized seconds. CUDA optimizer events start before gradient transfer and end after weight copy.

The subsequent execution review keeps fused AdamW, mmap, compact anchors and in-place CE 512 in every arm. Use the same `bench_update` command with `--updates 12` in place of `--updates 8`. Run the baseline and the two switches in all four combinations with a forward and a reverse pass across configurations. The optional flags are `--set train.offline_anchor_counts=true` and `--set train.check_loss_at_update=true`. The matched I/O group compares mmap alone with `--set train.num_workers=2 --set train.pin_memory=true --set train.non_blocking=true`, twice each. The original run groups carry their own source digest and the summarizer checks matching digests within each group. [Execution review summary](summary.json)

For the per-layer comparison, use the same 12-update command and replace `python scripts/benchmark_v2_training.py` with `TORCH_LOGS=recompiles python research/vela_v2_scale_4090/compiler_probe.py MODE`. Compare `eager`, `compile`, and `compile_stats_eager`, then repeat `compile_stats_eager` and `eager` in reverse order. Use fresh processes, unique output paths and the same default Inductor cache. The last mode places attention statistics outside the compiled graph. To exercise the normal training factory, use the original benchmark command with `--set train.compile_draft_layers=true`.

## Probe and GQA packing

The long-answer probe panel is the same `probe_regen.jsonl` as in the earlier pilot. Its SHA, sample order, image hashes, timing pairs and per-token results are included in the compressed artifacts. The original arrays of ranked indices and scores have digest entries in this archive.

```bash
for pair in 8:8 8:256 64:8 64:256; do
  qrows=${pair%:*}
  erows=${pair#*:}
  python scripts/benchmark_visual_probe.py --config "$CONFIG" --model-dir "$TARGET" \
    --input "$PROBE_ROWS" --media-dir "$IMAGES" --device cuda:0 --dtype bfloat16 \
    --layers 24,32 --top-k 256 --query-chunk-size "$qrows" --entropy-chunk-size "$erows" \
    --max-answer-tokens 64 --warmup 1 --repeats 3 --output "$RESULTS/q$qrows-e$erows.json"
done

python scripts/benchmark_tri_attention.py --context 16640 --visual-fraction 0.9846153846153847 \
  --anchors 48 --block-size 8 --heads 32 --kv-heads 8 --head-dim 128 --packed-docs 1 --image-spans 1 \
  --arms tri tri_grouped tri_owner speculators --speculators-root "$SPECULATORS" \
  --warmup 5 --repeats 15 --out "$RESULTS/grouped_v16384.json"
```

The routed diagnostic adds `--routed-k 256` and uses `--arms tri tri_grouped`. The paired ordinary trainer repeats the mmap+fused+CE512 arm with `drafter.attention_backend=vela_attn` and `drafter.vela_backward=kv_owner`, and varies `drafter.vela_grouped_forward`.

The direct-addressing sweep uses the same synthetic geometry and varies visual positions over `512 1024 4096 8192 16384`. For each visual length L, set `--context` to `L + 256` and `--visual-fraction` to `L / (L + 256)`. Use `--warmup 4 --repeats 12`. The exact arms are `flex speculators tri tri_owner tri_grouped tri_grouped_contiguous`. For `--routed-k 256` use `flex tri tri_grouped`. The separate multi-image case uses `--context 8192 --anchors 256 --packed-docs 2 --image-spans 2 --arms tri_grouped tri_grouped_contiguous` and the default visual fraction. Compare the `forward_ms` and `prepare_forward_backward_ms` fields to account for metadata construction. Nsight counters require raw CSV from the same device and arm. [Counter import](../../scripts/benchmark_tri_attention.py)

## Borrowed-KV rollout and adaptation

The rollout uses the unmodified validation split in `PREPARED/data/val.jsonl` and a parity SDPA verifier in sequential mode. The benchmark logs output IDs and per-round cache lengths for both arms. The fixed-anchor comparison instead uses held-out references regenerated as described in the preceding study, which provides the exact teacher distributions along existing prefixes.

```bash
python scripts/benchmark_shared_visual_generate.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$INITIAL" --output "$RESULTS/borrowed_rollout.json" \
  --limit 16 --new-tokens 32 --visual-limit 128 --warmup 1 --repeats 1

vlm-dflash train-opd --config "$CONFIG" --dataset-run "$PREPARED" --checkpoint "$INITIAL" \
  --run-dir "$ADAPT" --steps 64 --anchors 4 --branches 2 --objective on_policy_tv \
  --borrowed-visual-layers 1 17 33 --borrowed-visual-budget 128 \
  --set train.lr=0.00002 --set drafter.attention_backend=sdpa

python scripts/benchmark_shared_visual_generate.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$ADAPT/train/ckpt_final.pt" --output "$RESULTS/borrowed_adapted64_rollout.json" \
  --limit 16 --new-tokens 32 --visual-limit 128 --warmup 1 --repeats 1
```

## Visual sharding and staged continuation

```bash
torchrun --standalone --local-addr 127.0.0.1 --nproc-per-node=2 scripts/train_visual_sharded.py \
  --visual-rows 32768 --anchors 3 --steps 2 --out "$RESULTS/synth_32k"
torchrun --standalone --local-addr 127.0.0.1 --nproc-per-node=1 scripts/train_visual_sharded.py \
  --backend nccl --features "$PREPARED/features" --contract "$PREPARED/contract.json" \
  --checkpoint "$INITIAL" --anchors 4 --steps 2 --out "$RESULTS/offline_shard"
```

The Qwen3.5 training panel regenerates eight rows with the Qwen3.5 processor, a 24-token cap and a four-token minimum. The smoke uses a random one-layer DFlash checkpoint built for its contract with block size 4, two anchor slots and horizon 2. The stage runner uses two EDR and two TV updates, seed 42, LR 2e-5 and explicit teacher mode `indexed`. For visual EDR set probe layers `[3,7]` and Top‑32. Reissue the same command with `--resume` to reuse both verified stages. [Stage command and input hashes](raw/hybrid_stage_plan.json.gz)

## Recompute

```bash
cd research/vela_v2_scale_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-v2-scale-summary.json
cmp summary.json /tmp/vela-v2-scale-summary.json
```
