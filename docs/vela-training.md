# Multimodal block-drafter training

These opt-in paths target fixed-anchor DFlash on Qwen3-VL. The capture and training commands use the existing `vlm-dflash` configuration and feature-store format. For shape-level measurements, use the actual batch anchor count. The native sampler already limits its width to the smaller of the configured cap and the largest valid count in the batch.

## Exact execution

```yaml
drafter:
  attention_backend: vela_attn
  anchor_layout: compact
  vela_backward: kv_owner
  ce_chunk_size: 128
  ce_backward: inplace
```

`anchor_layout: compact` executes each kept block in full, including its clean anchor. The block map carries sample ownership and original spatial positions through the backbone. Scoring restores logical slot identities. The frozen vocabulary head can score supervised rows in chunks, recycling the private logits buffer for the hidden gradient. The in-place mode supports first derivatives of a frozen unsharded Linear head. The chunk size counts supervised hidden rows.

`vela_attn` partitions each query's visible keys into visual rows strictly before its anchor, text rows strictly before its anchor, and its own block. The kernel combines local normalizers with online softmax and handles grouped query attention. The explicit `kv_owner` backward assigns each physical context K/V tile to one writer. The default `atomic` backward also supports sparse visual routes. A torch reference is available on CPU. The original native FlexAttention remains available with `attention_backend: flex_attention`.

`drafter.vela_contiguous_context: true` enables direct K/V addresses for exact VelaAttn tiles that span at most two physical runs. It keeps indexed addressing for more fragmented tiles and is available in the ordinary trainer and `train-opd`. The option defaults to false. Compare `tri_grouped` and `tri_grouped_contiguous` in the microbenchmark, including the mask preparation time. [4090 sweep](../research/vela_v2_scale_4090/REPORT.md#长视觉前缀与连续地址)

For size-matched batch comparisons, `train.regroup.mode: anchor` orders examples by their actual anchor count. `lpt` assigns the longest estimated example to the least-loaded physical group with free capacity. Both use `train.regroup.sub_batch` and reuse the logical anchor table. Training logs count `backbone_rows`, `effective_positions` and head rows after backward across physical groups.

## Single-pass measurements and experimental routing

```yaml
capture:
  visual_probe:
    layer_ids: [24, 32]
    top_k: 256
    query_chunk_size: 8
```

Capture this store once on the Qwen3-VL target. Each selected layer supplies its actual normalized and rotated Q and K. Sparse query rows are scored against **all causally visible keys** for the denominator. Records include absolute predecessor positions, head/layer-averaged visual mass, full-vocabulary target entropy in nats, ranked original visual positions, and their scores. The store fingerprints the probe definition. One target forward provides each record. Measuring attention probabilities and the entropy head takes additional time and memory.

For an experimental training route, set `drafter.attention_backend: vela_attn`, `drafter.visual_top_k: 128` and optionally `drafter.visual_sink_tokens: 4`. Sink rows count toward the budget. Each block selects only from the latest probe strictly before its clean anchor. Routing limits explicit visual K/V while preserving text, own-block and document visibility. A routed checkpoint records its training contract and needs a matching inference adapter. The generic full-context decoder and export command flag this requirement.

For visual-weighted controlled CE, use a positive `drafter.visual_loss_lambda` and `drafter.visual_proxy_quantiles` containing strictly increasing cutpoints from a separate training calibration slice. The empirical CDF uses visual mass times target entropy divided by log vocabulary size. The slot multiplier uses the gold-label predecessor probe and detached drafter error probability; the loss is normalized by effective weight. The validation set is for evaluation. `train.regroup` currently requires a fixed denominator and must be disabled when using visual-weighted CE. The capture proxy, visually weighted CE and top-K routing can be evaluated separately.

## Measurement entry points

- `scripts/benchmark_v2_training.py` times complete real optimizer updates on a captured store and a matching published drafter checkpoint. It fixes the learning rate at zero for execution comparisons. Pass `--config`, `--features`, `--contract`, `--checkpoint`, a new `--out` directory and the normal `--set` overrides.
- `scripts/benchmark_tri_attention.py` measures mask preparation, forward, backward and allocator peaks. `--speculators-root` loads the SHA-verified upstream v0.8.1 implementation. `--routed-k` benchmarks a restricted attention pattern and reports its scope separately. Hardware DRAM counts require a real Nsight Compute counter capture.
- `scripts/benchmark_visual_probe.py` measures paired target passes with the probe enabled/disabled and compares the proxy with true full-vocabulary image/text KL on the same forced answer tokens. Give it local model weights and JSONL with image, question, answer or answer IDs, and an optional stratum.
- `scripts/benchmark_v2_scoring.py` captures actual pre-head hidden states and labels, then measures isolated scoring time, peak bytes above the resident head and inputs, and numerical differences from dense CE.
- `scripts/benchmark_multifidelity_control.py` runs the quarter-view gradient control as a diagnostic. It records measured cost, clipping and AdamW moments at fixed weights. Independent learning runs are required for time-to-quality claims.

## Continue from a published DFlash checkpoint

```bash
vlm-dflash train-opd --config CONFIG --dataset-run PREPARED_RUN \
  --checkpoint DFLASH_WEIGHTS --run-dir CONTINUATION --steps 24 \
  --objective on_policy_tv --teacher-mode tree --anchors 4 --branches 2
```

The prepared run supplies the regenerated reference answers and media. The Qwen3-VL teacher processes each image and its reference sequence once. For every optimizer update the active DFlash checkpoint samples fresh proposal suffixes. A trie merges identical histories at the same anchor, and the causal tree mask exposes each node to its own reference prefix and ancestors. `--teacher-mode serial` evaluates the same branches one cached suffix at a time. The output head is shared and frozen. The acceptance surrogate uses full-vocabulary overlap and prefix products from SpecOPD. [SpecOPD](https://arxiv.org/abs/2611.02846)

The Qwen3-VL branch-teacher API also accepts native video processor tensors and mixed image/video references. It preserves native three-axis positions and limits clean anchors to text. `scripts/benchmark_video_branch_teacher.py` reconstructs an existing video capture and compares serial and packed teachers on the same sampled histories, including one prefill and full-vocabulary projection per arm. [Native video reproducibility](../research/vela_v2_video_teacher_4090/REPRODUCE.md)

For Qwen3-VL continuation with projected draft context, use `--teacher-hidden-capture selected` to retain the draft's configured target layers and the normalized final state during each frozen teacher prefill. The teacher keeps the native full-attention KV cache for suffix scoring. The capture setting is part of the exact-resume training plan. [Selected teacher measurements](../research/vela_v2_selected_teacher_4090/REPORT.md)

Use `train-opd --video-panel PANEL.jsonl` for projected Qwen3-VL continuation on native video references. Each row supplies a unique ID and paths to decoded RGB NumPy frames, media metadata and an existing native capture summary. Resolve relative paths from the panel directory.

```json
{"id":"625-32k","frames":"625-frames.npy","media_metadata":"625-media.json","capture_summary":"capture_summary.json"}
```

The source validates the captured video, sampled clock, target, prompt and answer before building the training row. The 64K continuation used `--video-rope-chunk-rows 32768` and `--teacher-mlp-chunk-rows 8192` to limit frozen teacher prefill temporaries with AdamW state resident. Keep the panel and both settings for exact resume. [Native video OPD commands and results](../research/vela_v2_native_opd_4090/REPORT.md)

For a native video panel with `--teacher-hidden-capture selected`, `--teacher-prefill-cache-mib N` optionally retains frozen teacher tensors on the host with an LRU byte budget. A hit restores the original MRoPE, selected hidden states and KV to the training device. The active drafter still samples new proposals and evaluates their suffixes on every update. The cache starts cold on resume, and the journal reports stored, hit or oversize per reference. [Prefill cache measurements](../research/vela_v2_teacher_prefill_cache_4090/REPORT.md)

`--teacher-prefill-cache-lookahead N` uses the next N eligible references in the seeded training order to decide whether to write a cache miss. It skips writes when the reference has no upcoming use in that window or when fitting it would evict a reference used sooner. The window respects the planned step boundary. Journal statuses `no_reuse` and `protected` identify those two cases. [Low-budget cache comparison](../research/vela_v2_teacher_prefill_admission_4090/REPORT.md)

The OPD journal also records resident cache tensor bytes and evictions per reference. On resume, the summary aggregates the committed journal to report action counts, hit rate, peak resident bytes and total evictions. `residency_reference_count` shows how many references have byte and eviction telemetry, including when continuing a run with older journal entries. [Four-video cache comparison](../research/vela_v2_teacher_prefill_multiclip_4090/REPORT.md)

`scripts/benchmark_native_video_acceptance.py` measures continued DFlash weights with a separate video panel. It checks source and decoded-frame hashes against the training panel, verifies generated tokens against target-only HF greedy decoding, and records progress tokens per round, raw accepted draft tokens, and first-rejection counts. [Held-out native video protocol](../research/vela_v2_native_opd_holdout_4090/REPRODUCE.md)

`--objective off_policy_tv` uses the same overlap loss along retained reference histories. `--objective edr` computes occupancies and temporal-difference coefficients on the full recorded answer, then recomputes the fixed-budget sampled anchors for backward. At the final retained token the trajectory terminates. Stored greedy answers support a fixed-trajectory diagnostic. The target-sampling interpretation additionally assumes reference answers drawn from the target distribution. `--edr-visual-priority` optionally multiplies sampling priorities by a positive factor from `capture.visual_probe`; inverse inclusion weights preserve the sampled gradient target. [Expected Decoding Rounds](https://arxiv.org/abs/2610.10411)

Use `--time-budget-seconds` to stop OPD after the complete synchronized update that reaches the requested time. `--time-milestones-seconds 8 16` exports the first checkpoint crossing each target. `--steps` sets the learning-rate schedule horizon. Eval accepts `--record-acceptance-events` to archive the reached slots and the first rejection positions for visual-dependence analysis. `scripts/train_multifidelity_control.py` runs actual three-arm learning, and `scripts/train_mmflash_image.py --charge-preparation` includes its one-time paired teacher scoring in the budget. [Matched-time pilot](../research/vela_v2_time_frontier_4090/REPRODUCE.md)

Use `--stop-after` inside the original horizon and then `--resume` with the same options to continue. Resume validation binds the input checkpoint, resolved config, regenerated answers, image bytes and schedule. `train/ckpt_final.pt` is a standard DFlash weights file. `train/opd_last.pt` stores the optimizer and schedule.

For fixed-budget comparisons, `--save-weights-only` writes the initial, numbered and final weights with the training journal. Start a fresh optimizer by passing any numbered or final weights file as the next run's `--checkpoint`. Use the default resumable policy when the same optimizer and schedule must survive a restart. The training summary records the selected policy and the actual file sizes.

On Qwen3.5 dense or MoE, `train-opd --teacher-mode indexed` captures native convolution and recurrent snapshots at the sampled anchors and batches branches sharing an anchor. The historical default `tree` uses indexed replay on this family. Off-policy TV and EDR use one cache-free reference forward. A hybrid probe must select full-attention layers from the model's `text_config.layer_types`. [GDN scoring](../vlm_dflash/target/branch_scoring_gdn.py)

For Qwen3-VL borrowed-KV adaptation, select one source layer per draft layer with `--borrowed-visual-layers` and set `--borrowed-visual-budget`. The TV objectives train against the first eligible image rows within that budget and reuse the teacher prefill. The draft forward gathers the frozen K/V for differentiable SDPA. The checkpoint records the ordered targets and budget in `on_policy_training.borrowed_visual_kv`, which the no-copy generation path can replay. [Borrowing and generation](serving-bridge.md)

Add `--borrowed-anchor-execution packed` to execute the anchors of each reference in a single draft forward. The text prefix is projected once. Each anchor attends only to its own causal visual and text prefix and its own bidirectional noise block. Both `train-opd` and Stage 2 of `train_vela_v2_stages.py` accept the option and bind it to the resume plan. [Packed training measurements](../research/vela_v2_packed_borrowed_train_4090/REPORT.md)

The Qwen3-VL borrowed-KV path also accepts `train-opd --video-panel` with `--teacher-hidden-capture selected`. It preserves native video MRoPE and takes the first eligible visual rows. `benchmark_native_video_acceptance.py` reads the borrowed layer mapping and budget from a native-video continuation checkpoint and checks its outputs against greedy AR on a source-disjoint panel. [Native-video borrowed training](../research/vela_v2_video_borrowed_train_4090/REPRODUCE.md)

For per-anchor page routing, set `train-opd --visual-selection page_summary` with `--projected-visual-budget` or `--borrowed-visual-budget`. `--visual-summary-layer 33 --visual-summary-page-size 64 --visual-summary-stride 32` uses the serving geometry and keeps up to `ceil(visible_visual_rows/32)` rows within the specified cap. Omit the stride for a fixed budget. The teacher captures the last text query strictly before each anchor in one prefill. Each query ranks pages over the visual rows in its causal prefix, and the draft uses those original rows and MRoPE coordinates. [SGLang page-summary configuration](serving-bridge.md#sglang-0523-velaserve-worker)

Page routing supports reference CE and both TV objectives. With packed anchors, projected Routed VelaAttn and gathered borrowed attention each apply the selected rows per anchor. The prefix-only frozen visual backward option uses a cutoff mask. `--prepare-reference-prefill-cache` can persist the per-anchor routes for Stage 1. Projected and borrowed runs can share this cache when the probe layer, geometry and budget match, including PAVB output distillation. The native-video host prefill cache also retains routes for its sampled references.

## Full-step performance options

For 16 short-image samples per update on the 4090 pilot, start with `train.micro_batch_size=8` and `train.grad_accumulation_steps=2`. For runs that call for 64 samples per update, use 8×8 as the starting point. It processed 3.5% more samples per second and used 2.84 GiB less peak allocated memory than 16×4 in two synchronized windows per configuration. Keep the intended effective batch fixed when comparing micro-batch sizes. [Matched 64-sample measurements](../research/vela_v2_review_followup_4090/batch64/REPORT.md)

Use `train.optimizer_fused=true` for fused AdamW on CUDA. It reduced the full FP32 master update phase from 65.22 to 39.41 ms on the short-image workload. The optional `train.master_copy_foreach=true` showed no repeatable gain in that comparison. [Optimizer controls](../research/vela_v2_scale_4090/REPORT.md#微批优化器和数据)

On the 4090 short-image offline feature store, start with `train.offline_feature_mmap=true`, `train.num_workers=0`, and `drafter.ce_chunk_size=512` for in-place controlled CE. Two workers with pinned H2D reduced main-thread fetch time and lowered whole-update throughput by 9.1%. CE 1024 reduced head calls further and used more peak memory, with similar throughput. For long-answer Qwen3-VL capture on the same GPU, `capture.visual_probe.query_chunk_size=64` and `capture.visual_probe.entropy_chunk_size=256` reduced measured probe overhead from 26.55% to 5.66%. [Matched controls](../research/vela_v2_scale_4090/REPORT.md)

`train.offline_feature_mmap_cache_shards` sets the number of recently used mapped feature shards kept per loader process. The default is one. Values above one require `train.offline_feature_mmap=true`. Legacy pickle shards still load through the CPU fallback, which retains at most one eagerly loaded shard. Increasing the cap can reduce repeated shard deserialization during shuffled reads. Compare synchronized update throughput and process RSS on the intended store before raising it. The training benchmark reports cache hits and shard loads with zero loader workers. [Matched cache measurements](../research/vela_v2_feature_shard_cache_4090/REPORT.md)

`train.offline_anchor_counts=true` derives the compact anchor shape from the CPU loss mask in offline fixed-anchor DFlash controlled CE without regrouping. The sampler draws on the training device. `train.check_loss_at_update=true` checks all accumulated microbatch losses before AdamW when accumulation is greater than one. Both switches default to false. [4090 training comparisons](../research/vela_v2_scale_4090/REPORT.md)

`train.defer_step_metrics=true` delays reading the preceding update's scalar metrics until the next batch has been fetched. The training loop keeps every update row and flushes the metrics before checkpoints, validation, timing boundaries and normal exit. The finite-loss check runs at its usual point. Host-side per-update timings can include overlapping work, so compare synchronized timing windows. [Matched 4090 measurements](../research/vela_v2_review_4090/REPORT.md)

`train.compile_draft_layers=true` opt-in compiles DFlash decoder layers with dynamic shapes on CUDA FlexAttention. Attention counters run outside the compiled graphs. With deferred metrics enabled on both sides, layer compilation at 8×8 raised steady throughput by 8.2% and reduced peak allocated memory by 0.84 GiB on the short-image 4090 pilot. The first compilation added 15.06 s outside the measured window relative to eager with an existing FlexAttention cache. Consider both startup and steady update time when choosing the setting. The exact-resume plan records this switch because compiled BF16 arithmetic can change per-step predictions and gradients. [Matched 8×8 comparison](../research/vela_v2_review_followup_4090/compile64/REPORT.md)

On the matched 8×2 short-image workload, enabling layer compilation and deferred metrics together raised synchronized throughput by 12.6% and reduced peak allocated memory by 0.83 GiB. Total process time increased by 5.5 seconds on average in the 16-update pilot. The 67,584-video-token run measured 135.90 positions/s with FlexAttention and 135.11 with grouped exact VelaAttn and KV owner backward. Both comparisons run complete training updates with a zero learning rate. [Matched 4090 follow-up](../research/vela_v2_review_followup_4090/REPORT.md)

`drafter.vela_grouped_forward=true` packs Q heads with a shared target K/V head into the forward tile when using `drafter.attention_backend=vela_attn`. Exact attention can also use `drafter.vela_backward=kv_owner`. Compare these with the kernel sweep and the complete optimizer window. [Training benchmark](../scripts/benchmark_v2_training.py) · [Attention benchmark](../scripts/benchmark_tri_attention.py)

## Visual context parallel training

Run the two-rank CPU smoke to train the DFlash decoder with AdamW on synthetic features. Use `--visual-rows` to change the visual context length. The script reports ownership counts and the loss used in each update. [Torchrun launcher](../scripts/train_visual_sharded.py)

```bash
torchrun --standalone --local-addr 127.0.0.1 --nproc-per-node=2 scripts/train_visual_sharded.py \
  --visual-rows 32768 --anchors 3 --steps 2
```

For captured inputs the launcher accepts the matching `--features`, `--contract`, and `--checkpoint`. It memory maps feature shards at each rank, copies only owned visual rows and replicated text to the rank device, and preserves original row positions and MRoPE. Supply extra video placeholder IDs with `--visual-token-id` when they differ from the contract's image token. With `--out`, the launcher writes FP32 warm-start weights and a summary.

```bash
torchrun --standalone --nproc-per-node=8 scripts/train_visual_sharded.py --backend nccl \
  --features "$FEATURES" --contract "$CONTRACT" --checkpoint "$INITIAL" \
  --anchors 64 --steps 8 --out "$OUTPUT"
```

Set `--context-parallel-size 4` in the eight-rank example to run two four-rank context groups. Each group advances a different eligible captured record per update, so the store needs at least two eligible records. Rank zero scans the store for eligible records and broadcasts their ordered indices. With `--profile-phases`, `profile.rank_updates` keeps the per-rank sample identity, ownership and timings as well as the critical-rank summary. `--cpu-threads` controls the PyTorch compute threads per rank in the Gloo launcher. [Training mesh validation](../research/vela_v2_training_mesh_4090/REPORT.md) · [Mixed-length captured videos](../research/vela_v2_mixed_video_4090/REPORT.md)

With captured offline features and at least two data-parallel groups, `--length-bucket-steps N` stably sorts each window of `N × data_parallel_groups` eligible records by sequence length. The default zero follows store order. The last window can be shorter. A complete pass retains every eligible record and ties its anchor draws to its original position. Preserve the setting for exact resume. The option changes which records share an optimizer update, so use complete matching windows for execution comparisons and evaluate convergence separately. In the two-rank CPU Gloo video pilot, the mean absolute gradient-arrival gap fell from 4.16 to 0.88 seconds and synchronized update throughput rose 5.8%. [Length grouping comparison](../research/vela_v2_length_buckets_gloo/REPORT.md)

Set `--grad-bucket-mib` to pack consecutive compatible gradients for the training-world SUM into bounded buffers. Larger tensors are reduced directly. With `--profile-phases`, the summary reports submitted parameter collectives, input bytes, and the largest packing buffer for each rank. The default cap of zero uses one reduction per parameter. The rank-local Python API accepts the same setting as `grad_bucket_bytes` in bytes. [Gradient bucket measurements](../research/vela_v2_gradient_buckets_4090/REPORT.md)

Add `--overlap-gradients` with a positive bucket size in a single full-world context group. Ready buckets are reduced asynchronously at shared decoder backward boundaries. The profiler tracks the buckets issued during backward and the readiness reductions separately. Use `--cuda-trace-step 4` on NCCL runs to export per-rank Kineto traces and pass the run directory to [the trace summarizer](../scripts/summarize_visual_sharding_nccl.py).

With projected features, `--frozen-visual-kv` keeps the projected forward values and detaches visual K/V for backward. To use the target's native K/V, capture a Qwen3-VL video with `--borrowed-visual-layers 24 28 33` on [the video capture launcher](../scripts/capture_video_features.py), substituting the target layers in draft order. The native store holds text hidden taps and four physical visual shards by default. Use `--native-borrowed-kv` with the captured store, matching contract and initial checkpoint in a single context group. The context size must divide the number of stored visual shards. Each rank reads its own visual partition, and the draft projects only text and noise. `--prefetch-native-kv` opts into pinned-host prefetch and a dedicated CUDA copy stream for the next reference.

Use `--draft-dtype bfloat16` for BF16 draft computation, features and frozen heads. Visual attention promotes one K/V chunk at a time and accumulates its softmax statistics in FP32. The vocabulary loss, global parameter gradient SUM, master weights and AdamW moments use FP32. The default compute dtype is FP32. The rank-local Python API takes the optimizer's FP32 parameters in draft parameter order through `master_parameters`. [Long-video precision comparison](../research/vela_v2_sharded_bf16_4090/REPORT.md)

Set `--save-state-every N` to atomically replace `train_state.pt` every N completed updates and at the end. Resume through `--resume-state` with the same inputs, mesh, seed, precision and training options and a fresh `--out`. The `--steps` target includes previously committed updates. The state carries replicated FP32 weights, AdamW moments and each rank's data cursor and RNG. Allow space for the committed file and the replacement being written. Checkpoint wall time is reported separately from the profiled update windows. [Recovery and failure-injection validation](../research/vela_v2_sharded_resume_4090/REPORT.md)

For a custom loader, choose one unpadded reference per step and replicate its token IDs, loss mask and text features. Include the `position3` coordinates for spatial RoPE. Assign each visual row and whole anchor block to one rank. Empty visual or anchor assignments are valid. Select and order features by `draft.target_layer_ids` and supply the matching frozen embedding and vocabulary head from `target_head.pt`. [Capture-layer selection](../vlm_dflash/dflash/features.py)

The offline launcher builds one device buffer in owned-visual-then-text order. It releases that buffer after the optimizer update and before loading the next record. Custom loaders can pass the same layout as `packed_hidden` with `visual_hidden=None` and `text_hidden=None`. The per-segment API still accepts separate feature tensors. [Long-video buffer measurements](../research/vela_v2_packed_visual_4090/REPORT.md)

After initializing the default process group, call the step on every rank with its shard. [Rank-local training API](../vlm_dflash/dflash/visual_sharded_training.py)

```python
from vlm_dflash.dflash.visual_sharded_training import VisualShardedBatch, visual_sharded_train_step

batch = VisualShardedBatch(
    input_ids=input_ids, loss_mask=loss_mask, anchors=local_anchors,
    visual_positions=local_visual_positions, visual_hidden=local_visual_hidden,
    text_positions=text_positions, text_hidden=text_hidden,
    multimodal_position_ids=position3,
)
step = visual_sharded_train_step(draft, batch, optimizer, embed_tokens=embed_tokens, lm_head=lm_head)
```

Each rank projects its visual shard, shared text and private noise through the existing DFlash layers. Attention exchanges queries, partial softmax states and their gradients within the context group. Pass `context_group` to scope these exchanges to a subgroup. Every reference contributes to one supervised-weight denominator and the default group sums the replicated parameter gradients once. Ranks must start from identical draft parameters, optimizer states and frozen target weights. The API covers plain bidirectional fixed-anchor DFlash with static RoPE frequencies. [Distributed attention](../vlm_dflash/dflash/visual_sharded_attention.py)

Two CPU Gloo ranks match the dense trainer's hidden states, owned visual-feature gradients, replicated parameter gradients and AdamW updates. A single NCCL rank ran two updates on captured Qwen3-VL-8B features. Multi-GPU NCCL throughput and captured long-video behavior require device validation. [Model parity test](../tests/test_visual_sharded_training.py)
