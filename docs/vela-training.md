# Single-GPU multimodal block-drafter training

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
