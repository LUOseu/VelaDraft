# Serving bridge

## Native Qwen3-VL-8B runs (2026-11-28)

The 4090 runs exercise native AR, projected draft K/V and borrowed visual K/V under concurrency in vLLM 0.22.1 and SGLang 0.5.23. Both reports record actual token differences from the same engine's AR arm, throughput and native cache observations. [vLLM results](../research/vela_v2_runtime_4090/REPORT.md) · [SGLang results](../research/vela_v2_sglang_4090/REPORT.md)

The SGLang video runs use the original Video-MME MP4 files and native video preprocessing. At 37,632 video tokens per request, the borrowed worker reads 75,264 target KV rows in a two-request proposal batch. Both speculative paths match AR over two 32-token descriptions. The report also records official grading on a four-video, 12-question subset. [Native video results and replay](../research/vela_v2_native_video_4090/REPORT.md)

## Original vLLM 0.22.1 bridge status (2026-10-14)

- **What you can export today:** `export` (and `export --format hf`) writes an
  HF-style *weights + metadata bundle* — `config.json`, `draft_config.json`,
  `target_contract.json`, `algorithm.json`, `model.safetensors`, `model_card.md`,
  `checksums.json`. It is a self-describing training artifact, not a model
  class that every `AutoModel` / vLLM / SGLang can load as-is.
- **What can load it today:** this repo's `load_export` / `demo` / `eval`, and
  the experimental vLLM bridge (converter + check harness for vLLM 0.22.1's
  native `dflash` method; weights load, generation runs, metrics readable).
- **What production serving still lacks:** a complete serving correctness
  verification on a pinned runtime, and closure of the recorded AL gap
  (-17% vs the in-repo sequential path). Until both are resolved there is
  **no vLLM/SGLang support claim** and no quotable speed number.

The repo trains, evaluates and exports drafters; the only in-repo token-exact
inference path is the sequential verifier. The original bridge gate
(greedy token-exactness on ≥32 prompts) failed at 5/32 and was **retired as a
criterion for this stack** (R-20261014-24/25: the engine is not token-reproducible
even against itself) — retirement is not a pass, and a complete serving
correctness verification remains outstanding. Full numbers, divergence
analysis and registered gaps: [`plan/WP5_REPORT.md`](plan/WP5_REPORT.md)
(runs R-20261014-14/15/16/24/25).

## Build status (2026-10-14)

- vLLM **0.22.1** ships a native `dflash` speculative-decoding method
  (`DFlashProposer` + `DFlashDraftModel`) that consumes the same draft
  architecture this repo ports: block mask tokens embedded via the target's
  input embeddings, auxiliary target hidden states, shared target
  embed_tokens/lm_head.
- Implemented here: `vlm_dflash/export/vllm_bridge.py` (export ->
  speculators-format draft, weights copied unchanged, tensor
  names/shapes validated, `bridge.json` + `VLLM_DRAFT.md` written),
  `scripts/export_vllm_draft.py` (CLI), `scripts/vllm_bridge_check.py`
  (two-phase target-only vs dflash greedy check + `llm.get_metrics()`
  spec-decode accounting), `scripts/probe_divergence_margin.py` (frozen-prefix margin replay with a
  causal gate; HF-assisted diagnostic only), 5 bridge + 7 probe CPU tests.
- Verified end-to-end on the frozen 3B DFlash checkpoint: the draft loads
  (`DFlashDraftModel`, aux layers `(2, 18, 34)` -> internal `(1, 17, 33)`,
  mask 151669, n_spec 7), generation runs, metrics are readable.
- **Not achieved:** token-exact greedy output. On 32 pinned prompts,
  vLLM-dflash matched its own target-only output on 5/32; AL 1.4059 vs
  in-repo sequential 1.6866/1.6924 on identical weights (the margin probe
  observed small top1-top2 margins at the 4 traced flips; the later
  same-engine diagnosis `R-20261014-24/25` showed the engine is not
  token-reproducible even against itself - same-engine reruns agree 12/32,
  and an instrumented rejection-sampler dump found 0 genuine inconsistencies
  within the sampled range (5 prompts / 467 spec steps; 14 exact bf16
  tie-branch) - so token-exactness is retired as a criterion for this stack
  and no bridge/acceptance logic error was observed there; a complete
  serving correctness verification remains outstanding). The remaining AL
  gap (-17%)
  is registered as the open blocker; until it is closed, no vLLM number is
  quotable.

## Why "exported checkpoint" ≠ "serving-compatible"

A zoo export is HuggingFace-style *weights plus JSON metadata*: an LLaVA/Qwen
config (`config.json`), the drafter's `draft_config.json`, the target contract
(`target_contract.json`), the algorithm record (`algorithm.json`) and
`model.safetensors`. A serving runtime (SGLang, vLLM, TensorRT-LLM, …) consumes
something quite different:

| Concern | Export | Serving runtime expects |
| --- | --- | --- |
| Weight layout | single safetensors, one state dict | runtime-specific module mapping (fused QKV, sharded weights) |
| Block forward | draft config + attention backend name | a registered model class implementing the runtime's forward API |
| Verify path | in-repo sequential verifier (token-exact) | runtime's speculative-decoding scheduler and KV bookkeeping (bonus tokens, cache rollback) |
| Multimodal conditioning | captured hidden states + image spans (training-side) | runtime's own vision tower + MRoPE position ids re-derived per step |
| Mask token | `mask_token_id` recorded in the contract | extra embedding row registered as a special token |
| Precision/quantization | bf16/fp16 weights | runtime's quantization format (fp8/int4/int8) |

Two of these are silent-failure traps: (1) verifying with a *different*
attention backend changes near-tie logits in bf16 (the DSpark token-exact gate
failure fixed in v0.3.0 came from exactly this); (2) serving against a
different head than the one recorded in `target_contract.json`
(tied embedding vs the target's own `lm_head`) collapses acceptance to ~1.0
without any error. Any bridge must therefore consume `target_contract.json` and
fail loudly on mismatch, exactly like `train`/`eval`/`export` already do.

## Smallest honest first step (status 2026-10-14: steps 1-3 implemented; step 4 gate NOT passed; step 5 not reached)

Pick **one** target, **one** drafter, **one** runtime and build a thin adapter:

1. Qwen2.5-VL-3B-Instruct target + the frozen DFlash export
   (`qwen25vl-3b-dflash`, AL 1.6298) + one runtime that already supports
   Qwen2.5-VL speculative decoding (SGLang or vLLM draft-model API).
2. Register the draft block model as a module from `draft_config.json`
   (three draft layers, block size 8, anchors 256).
3. Port the verification bookkeeping from `vlm_dflash/eval/run.py`
   (sequential verify: accepted tokens, bonus token, cache rewind) onto the
   runtime's spec-decode hooks.
4. Prove correctness on the pinned prompt set under the stack's current
   acceptance protocol. The original gate — **greedy token-exactness against
   target-only decoding on ≥32 prompts** with the runtime's own target call —
   failed (5/32) and was retired in `R-20261014-24/25` because the engine is
   not token-reproducible even against itself; the replacement (a complete
   serving correctness verification) is still outstanding. No speed number
   before it lands.
5. Only then measure latency (time-to-first-token, inter-token, tokens/forward)
   and state hardware + verification mode next to every number.

What the WP5 build actually used: vLLM 0.22.1's native `dflash` method on
Qwen2.5-VL-3B-Instruct (steps 1-3 done via the converter + harness); the
step-4 gate failed (5/32 token-exact; `R-20261014-24/25` later diagnosed it
as bf16 tie flips + engine run-to-run nondeterminism - same-engine 12/32,
0/467 genuine inconsistencies - and retired token-exactness as a criterion)
and the residual AL gap (-17%) is the registered blocker
(`plan/WP5_REPORT.md`).

## What must not be claimed until it is real

- No "vLLM/SGLang support" line in the README until a complete serving
  correctness verification lands on a pinned runtime version (the retired
  token-exact gate does not count as either pass or requirement-relief).
- No speedup claim from a non-exact path (`parallel` / `strict_parallel` are
  diagnostics; see `docs/verification-modes.md`).
- No re-labeled AL: runtime acceptance must be measured with the same
  `AL = new_tokens / target_verification_steps` definition and the same prompt
  set as the in-repo numbers, otherwise the tables are not comparable.
- No vLLM AL or latency table until the registered AL gap (1.4059 vs
  1.6866/1.6924 on identical weights, `plan/WP5_REPORT.md`) is resolved and
  the serving correctness verification has landed on the pinned prompt set.

## What the repo already provides for the bridge

- self-describing exports (`checksums.json`, `model_card.md`, contract +
  algorithm JSON) so a bridge can validate what it loaded;
- `target_contract.json` with mask token, MRoPE sections, draft layer ids,
  pixel bounds and the head record;
- the equivalence harness and the frozen DFlash baseline
  (`tests/reference_dflash/manifest.json`) to regression-test a bridge against
  the reference acceptance;
- provenance gates that make teacher/target drift fail loudly.

## Borrowing target visual K/V

`vlm_dflash.serving.shared_visual_kv` reads target-owned K/V pages in place and merges visual attention with the drafter's local text and bidirectional noise attention. A caller provides verified per-request slot IDs and keeps the underlying allocation live across CUDA Graph replay. The page-table helper resolves original visual positions through each request's block table and excludes positions outside its current committed prefix. Select the storage layout explicitly when borrowing a native cache tensor.

`python -m vlm_dflash.serving.shared_visual_proposer` exercises one HF Qwen3-VL DFlash proposal round using chosen target attention layers. Its reference gathers the same target K/V and uses SDPA. The experimental representation uses verifier K/V for visual tokens, while the published DFlash checkpoint normally derives visual K/V from captured hidden states. Cache aliasing and agreement with the gathered reference establish correctness for the borrowed representation.

For end-to-end greedy acceptance at a fixed visual budget, pass `--visual-limit 128 --arms projected_kv projected_budget borrowed_kv` to `scripts/benchmark_shared_visual_generate.py`. The two budgeted arms use the same first 128 visual positions and the verifier still consumes the full prompt. Add `--draft-attention-backend sdpa --arms projected_budget borrowed_sdpa borrowed_kv` in a separate run to compare projected and borrowed representations under SDPA and measure the effect of direct page attention. `borrowed_sdpa` gathers visual K/V temporarily while keeping the persistent draft cache text-only. [Matched acceptance measurements](../research/vela_v2_borrowed_budget_4090/REPORT.md)

`scripts/calibrate_borrowed_visual_layers.py` screens layer substitutions on two image-disjoint slices of regenerated training references. Use `--arms projected_budget borrowed_kv borrowed_candidate --compare-target-layer-ids` in the rollout harness to measure the alternative and the default at the same visual budget on held-out prompts. [Calibration and held-out measurements](../research/vela_v2_visual_layer_mapping_4090/REPORT.md)

The greedy HF verifier accepts an optional width callback. Per-round margins and earlier accepted-prefix outcomes can calibrate a verifier cost policy. The allocator uses calibrated conditional success probabilities and per-width measurements of the current target. The benchmark times the complete request independently of the profile used for allocation. [Paged attention benchmark](../scripts/benchmark_shared_visual_kv.py) · [Adaptive verification benchmark](../scripts/benchmark_adaptive_verification.py)

### Native cache bindings for out-of-tree proposers

Bind each proposal round from the active target worker. Supply visual positions on the original token axis, the committed target prefix length, and the proposal anchor in current request order. The adapters cap each selection at the earliest of those two boundaries and the engine's device sequence length. A shared prefix page remains visible to every request whose scheduler mapping authorizes it. If two selected positions in one request resolve to the same physical slot, attention uses its first occurrence. [Native bindings](../vlm_dflash/serving/native_visual_kv.py)

- **vLLM V1 0.22.1 FlashAttention.** Pass each target `Attention.kv_cache` from `runner.compilation_config.static_forward_context[layer_name]` in draft layer order. Use the active target layer's `FlashAttentionMetadata` and `runner.input_batch.block_table[target_kv_group_id]` for its cache group. The adapter checks that the metadata table aliases the worker table. FlashAttention exposes `[2, pages, page_size, heads, dim]` even when the physical storage uses HND strides. All kernel pages of allocator block zero are reserved. In the padded DFlash path, derive the committed prefix by subtracting `num_rejected_tokens_gpu` from the pre-expansion device sequence lengths, as the proposer does. Select the target group explicitly since the metadata passed to the stock drafter can describe its own group. [V1 cache binding](https://github.com/vllm-project/vllm/blob/v0.22.1/vllm/v1/worker/utils.py) · [FlashAttention layout](https://github.com/vllm-project/vllm/blob/v0.22.1/vllm/v1/attention/backends/flash_attn.py) · [V1 block tables](https://github.com/vllm-project/vllm/blob/v0.22.1/vllm/v1/worker/block_table.py) · [V1 DFlash proposer](https://github.com/vllm-project/vllm/blob/v0.22.1/vllm/v1/spec_decode/dflash.py)
- **SGLang 0.5.23 dense MHA.** Pass `target_worker.model_runner`, the active batch carrying `req_pool_indices` and device `seq_lens`, and target layer IDs in draft layer order. In `DFlashWorkerV2`, use the decode batch before verification extends it, where `prefix_lens = batch.seq_lens`. The adapter uses the target runner's request pool and `token_to_kv_pool.get_kv_buffer(layer_id)`. Direct NHD slot buffers and HND page buffers become views over the same storage. The dummy request row and the first physical page are reserved. The runner's translator must report that no read-ID translation is needed. [SGLang DFlash worker](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/speculative/dflash_worker_v2.py) · [Dense MHA and request pools](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/memory_pool.py) · [KV index translator](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/kv_index_translator.py)

```python
from vlm_dflash.serving.native_visual_kv import borrow_sglang_visual_round, borrow_vllm_v1_visual_round

# At the vLLM worker handoff
borrowed = borrow_vllm_v1_visual_round(
    target_layer_caches, target_flash_metadata, target_block_table, visual_positions,
    committed_lens=committed_lens, anchor_positions=anchor_positions,
    local_visibility=local_visibility,
)

# At the SGLang worker handoff
borrowed = borrow_sglang_visual_round(
    target_model_runner, active_batch, target_layer_ids, visual_positions,
    committed_lens=committed_lens, anchor_positions=anchor_positions,
    local_visibility=local_visibility,
)

# The repository DFlash model already accepts the bound round
hidden = draft(
    position_ids=local_positions, multimodal_position_ids=local_mrope,
    target_hidden=local_text_features, noise_embedding=noise_embedding,
    borrowed_visual_kv=borrowed,
)
```

Use a single full-attention target cache group on vLLM and direct, unquantized pools on SGLang. The proposer supplies its local text and noise and aligns its queries with the target cache's positional coordinates. For a padded local batch, bind Boolean `local_visibility` with shape `[batch, query_rows, local_kv_rows]`. Set it for real local context and the permitted positions of each noise block. Keep the scheduler's pages resident through the last read and bind again after the row order or mapping changes. Tests cover ragged DFlash forwards, pointer identity, shared prefixes and CUDA Graph replay with updated metadata on representative layouts. The native reports above cover concurrent requests. Shared-prefix reuse and forced native preemption remain follow-up cases. [Binding tests](../tests/test_native_visual_kv.py)

### SGLang 0.5.23 VelaServe worker

The `velaserve` plugin replaces the proposal path in SGLang's `DFlashWorkerV2`. It projects the prompt's text rows and the verifier's committed input rows into request-owned draft K/V. Each proposal reads the target's current image or video slots alongside that text and the new noise block. SGLang runs the target forward, greedy rejection, and cache commit. The pinned Qwen3-VL wrapper also needs a capture callback on its language model. The plugin installs it on the target worker instance before SGLang initializes target attention. [Worker](../vlm_dflash/serving/sglang_worker.py) · [Pinned Qwen3-VL model](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/models/qwen3_vl.py)

Install this repository in the pinned SGLang environment to register the plugin. Convert a local `vlm-dflash export` directory and supply one zero-based target attention layer ID per draft layer. `VISUAL_LAYERS` controls the borrowed pages. The converter preserves the checkpoint's separate hidden-state capture IDs and verifies the recorded local target and processor fingerprints, full tensor shapes, and MRoPE geometry. `bridge.json` records the mapping and the SHA-256 of the unchanged draft weights. [Converter](../scripts/export_sglang_draft.py)

```bash
python -m pip install -e .
python scripts/export_sglang_draft.py --export "$VELA_EXPORT" --out "$SGLANG_DRAFT" \
  --target "$TARGET" --visual-layer-ids "$VISUAL_LAYERS"

SGLANG_PLUGINS=velaserve VELA_SGLANG_TARGET_LAYERS="$VISUAL_LAYERS" \
  python -m sglang.launch_server --model-path "$TARGET" --dtype bfloat16 \
  --speculative-algorithm DFLASH --speculative-draft-model-path "$SGLANG_DRAFT" \
  --disable-radix-cache --disable-overlap-schedule
```

PAVB checkpoints use the same converter and launch command. Set `VISUAL_LAYERS` to the checkpoint's trained `dflash_config.pavb.target_layer_ids` in draft layer order. The converter checks the bridge and optional visual query tensors and records the `VelaPavbDFlashDraftModel` architecture for the borrowed worker. Each proposal uses one attention softmax across the local draft and borrowed target pages, then applies the trained bridge to the visual contribution. A separate visual query uses the target's generation MRoPE coordinates. The local query and text K/V follow the draft checkpoint's RoPE configuration. `velaserve.pavb` reports the active settings, and `velaserve.draft_visual_kv_bytes` reports zero because visual K/V stays in the target cache. CPU tests cover weight loading and the eager and graph staging paths. Live CUDA Graph capture and quality and throughput measurements require a GPU run. [Conversion tests](../tests/test_export_sglang_bridge.py) · [Native attention tests](../tests/test_sglang_pavb.py)

The optional PAVB score parameters are trained with `train-opd --pavb-visual-lse-bias` and `--pavb-key-bridge`. The per-head β starts at zero and shifts the visual partition's log-normalizer inside the shared softmax. The key bridge starts at the identity and applies its transpose to the visual query in the rotary channel pairs, so the target's stored K/V can be used as-is. The HF path loads the flags from the checkpoint, and the SGLang converter validates and carries both parameter layouts into the borrowed worker.

Use greedy requests with `temperature=0`. This stage covers one NVIDIA CUDA replica, dense Qwen3-VL and resident unquantized attention pools. Eager proposals use request-sized text allocations by default. Disabling reusable radix prefixes ensures SGLang captures the text needed for each request. The worker checks storage identity on the first proposal that resolves visual slots. Scheduler snapshots expose valid visual rows, the native draft-pool status and request-owned text K/V. Freeing a native request row also releases its owned text K/V. For the projected control, set `VELA_SGLANG_CAPTURE_ONLY=1` with the visual layer variable unset. This attaches the capture callback and runs native DFlash proposal and verification.

Enable borrowed draft backbone capture with `VELA_SGLANG_PROPOSAL_GRAPH_BATCHES=1,2,4,8`. Set `VELA_SGLANG_PROPOSAL_GRAPH_TEXT` and `VELA_SGLANG_PROPOSAL_GRAPH_VISUAL` to the per-row staging capacities. Both default to 2,048 tokens. Each configured physical batch captures on its first eligible proposal. Subsequent rounds update positions, slots, text K/V and active lengths. Proposals outside the selected sizes or capacities use the eager path. Graphs keep direct target page views and are released when the page pool changes or is cleared. The native sampler and target verifier run through SGLang's own dispatch. The load harness exposes the same controls with `--proposal-graph-batches`, `--proposal-graph-text` and `--proposal-graph-visual`, independently of `--target-graph`. [Draft graph measurements](../research/vela_v2_sglang_proposal_graph_4090/REPORT.md)

The paired 4090 runs cover concurrency 1/8/16/32/64, Poisson and burst loads with real images. All arms completed the offers. The 64-concurrency window observed 64 requests in one borrowed proposal and measured lower throughput than AR. The report also records greedy output differences and a separate target-verification CUDA Graph smoke. [GPU results](../research/vela_v2_sglang_4090/REPORT.md) · [Worker tests](../tests/test_sglang_worker.py) · [Conversion tests](../tests/test_export_sglang_bridge.py)

For native visual selection, set `VELA_SGLANG_VISUAL_ROUTE=stride:32` or `VELA_SGLANG_VISUAL_ROUTE=attention:32:33`. Both request a budget of `ceil(visual_tokens/32)` on fully mapped inputs. The attention route uses the post-RoPE query from the last committed row at target layer 33, averages per-head softmax over visible visual keys, and maps its selected logical positions to the current target page table. Prefill uses eager execution. Target verification supports eager and dense full CUDA Graphs on one stream. The worker records verifier queries inside capture and reads the active prefix of replay rows before gathering the committed row. The load harness combines `--visual-route` with `--target-graph` and the separate draft graph options. [Native long-video route measurements](../research/vela_v2_sglang_visual_route_4090/REPORT.md) · [Target and draft graph integration](../research/vela_v2_sglang_target_route_graph_4090/REPORT.md)

Set `VELA_SGLANG_VISUAL_ROUTE_BACKEND=triton` or pass `--visual-route-backend triton` to score batches directly against target key pages. The worker skips text-only requests, groups visual lengths to bound padding and scratch space, and restores the native row order after ranking each request under its own budget. The scorer uses FP32 accumulation and the same conditional visual probability rule as the Torch path. [Operator and load measurements](../research/vela_v2_sglang_paged_route_4090/REPORT.md)

For page-summary routing, set `VELA_SGLANG_VISUAL_ROUTE=page-summary:32:33:64:8:0.8` or pass `--visual-route page-summary:32:33:64:8:0.8`. This uses the `ceil(visual_tokens/32)` budget, target layer 33, logical pages of 64 visual rows, an eight-round refresh interval and a cosine threshold of 0.8. `page-summary:32` uses the last mapped target layer, 32-row logical pages and the same refresh settings. Set the threshold to `-1` to use the interval and acceptance triggers alone. This mode uses Torch query scoring, eager target prefill and either eager or dense full-graph target verification.

Append `:cooldown` to a page-summary route with an explicit eight-round interval and a cosine threshold greater than `-1`. For example, `page-summary:32:33:64:8:0.8:cooldown` waits eight speculative commits between refreshes, then checks the cosine drift of an EMA query and forces a refresh at sixteen. The EMA uses weight 0.25 for a new query. The cooldown policy disables acceptance-triggered refreshes.

At the end of prefill, the worker stores per-channel min/max bounds for logical visual pages. It reserves up to four earliest visual rows as sinks and excludes their keys from the page scores. One third of the remaining budget goes to a uniform skeleton over the visual timeline, rounded down. Signed query bounds rank the pages for the other slots. Rows keep their original prompt positions and their rotary coordinates in the target cache. After each verified round, the worker refreshes if the commit length is one, the interval has elapsed or the accepted tail query has cosine similarity below the threshold against the last refresh query. The cosine check uses one device readback for the eligible requests in each batch. Proposals use the cached route and resolve its selected rows through the current target page table.

For a matched route comparison, run `page-summary:32:33:64` and `stride:32` on the same requests. TTFT includes summary construction. TPOT includes refresh and route reuse during decode. `velaserve.visual_route` reports summary builds, summarized rows and pages, and refresh counts by trigger. The prior long-video results linked above measured token-level attention routing.

For greedy DFlash with an eager FlashInfer target, pass `--verify-width-by-visual 256:5:2` or set `VELA_SGLANG_VERIFY_WIDTH_BY_VISUAL=256:5:2`. Requests below the visual-token threshold offer five drafted slots to the verifier. The remaining requests offer two. Each target sequence still includes its anchor. Mixed widths enter one compact target forward and keep SGLang's original KV reservation and scheduler commit contract. Active LoRA or requests that need full logits use the dense path. Per-request `spec_cap_lens_histogram` records evaluated widths including the anchor. `spec_num_proposed_drafts` continues to describe the fixed-width draft output. [Physical verification and timings](../research/vela_v2_sglang_compact_verify_4090/REPORT.md)

The static width policy also supports a Triton target. For compact target CUDA graphs, set the engine's `attention_backend` to `triton`, keep SGLang's built-in target graphs disabled, and pass `--compact-target-graph-batches 2 4 8 16` or set `VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES=2,4,8,16`. A graph key combines actual batch size and total query-row capacity. Each replay refreshes the request boundaries and target page indices. Extra rows come after the last live causal query and write to the reserved target sink page. Only live queries enter native acceptance and commit. Batches without a usable graph run compact Triton eagerly. The scheduler reports graph replays, layout changes, and padding rows separately from request width histograms. [Compact target graph replay](../research/vela_v2_sglang_compact_graph_4090/REPORT.md)

With `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1`, a live compact replay gets one native `target_verify` device interval. The capture warmup and graph construction run outside that timer. The long-video replay audit records matched eager and replay time on the same input and checks all target K/V layers. [Long-video graph and timing audit](../research/vela_v2_sglang_video_compact_graph_4090/REPORT.md)

With `--verify-calibrated-policy "$POLICY"` or `VELA_SGLANG_VERIFY_CALIBRATED_POLICY`, a matched physical batch and prefix-length bucket uses measured FlashInfer verifier costs with calibrated conditional acceptance. Live features are visual probability mass from the prior committed query over the whole causal prefix and the first drafted slot’s top-two logit margin. The bundle binds model configs, draft weights, dtype, page size and routing configuration. Batches outside the measured profile use full verification width. Use the direct eager FlashInfer target and Triton attention routing for this policy. [Native calibrated budget measurements](../research/vela_v2_sglang_calibrated_budget_4090/REPORT.md)

A `sglang-native-width-policy-v2` bundle binds a direct Triton target and carries separate costs for eager target execution, first graph capture and hot replay. Add the bundle's batch sizes via `--compact-target-graph-batches` to enable graph selection. Omit that flag to use the same bundle's eager costs alone. The allocator compares available measured costs for each verification total. A cold choice spreads the measured setup cost over the bundle's explicit `capture_horizon`. When the cache is full or a compatible graph measurement is missing, the allocator uses the measured eager cost for that total. The scheduler reports actual full, eager, capture and replay decisions. [Graph-aware calibration](../research/vela_v2_sglang_graph_budget_4090/REPORT.md)

The worker also checks whether full width wins for all feature strata under the currently available execution costs. It can then skip visual mass and first-slot margin collection for verification budgeting. If a graph becomes available and changes the price table, the worker rechecks that table and collects live features when the decision depends on them. [Long-video calibration and cold-cache shortcut](../research/vela_v2_sglang_video_graph_budget_4090/REPORT.md)

If full width has sufficient calibration evidence and strictly lower measured cost than every smaller profiled total, the worker can select it before collecting allocation features. For one or two requests, it also evaluates all possible feature strata and pooled evidence. If all outcomes agree, the worker uses the common width vector directly, including compact widths. Graph-aware policies use the current effective prices for this check. `featureless_full_batches` and `featureless_compact_batches` report the two shortcut outcomes. [Feature ablation and shortcut measurements](../research/vela_v2_sglang_pool_ablation_4090/REPORT.md)

With borrowed DFlash and a BF16 deterministic Triton target, `VELA_SGLANG_VERIFY_DECODE_REPLAY=1` verifies every causal candidate row through native decode attention. Enable deterministic inference and disable SGLang's built-in target graphs. The worker builds the prefix and candidate slots once per batch and uses native candidate writes and commit. Pass `--verify-decode-replay` for full width or combine it with `--verify-width-by-visual` for static widths. The static policy also supports plugin-owned graphs with `--compact-target-graph-batches`. Captures use the live row count, and batches outside configured graph sizes or the graph cache capacity use eager. Scheduler snapshots report batch and row counts for eager, compact, mixed-width, and graph replay. [Full-width measurements](../research/vela_v2_sglang_production_decode_replay_4090/REPORT.md) · [Mixed-width eager](../research/vela_v2_sglang_ragged_decode_replay_4090/REPORT.md) · [Deterministic compact graphs](../research/vela_v2_sglang_graph_replay_4090/REPORT.md)

For learned replay widths, combine `--verify-decode-replay` with `--verify-calibrated-policy` pointing to a `sglang-native-width-policy-v3` bundle. The bundle binds the deterministic Triton replay execution and indexes measured costs by the entire batch of prefix-length buckets. This distinguishes one short and one long request from two long requests. Requests in unprofiled batch shapes fall back to full width. [Replay policy measurements and fitting](../research/vela_v2_sglang_replay_policy_4090/REPORT.md)

A `sglang-native-width-policy-v4` bundle can add measured first-capture and warm replay prices at the exact live row count. Use the bundle with `--compact-target-graph-batches` matching its measured batch sizes. Without that option the same bundle uses eager prices. Cold dispatch divides capture setup by the estimated reuse within the active batch, capped by the bundle's replay horizon. The estimate uses the shortest remaining output budget and the fastest calibrated expected progress for the candidate shape. Warm dispatch uses the steady measurement for the cached shape. Uncached shapes without a measured first capture use eager. [Exact graph replay calibration](../research/vela_v2_sglang_replay_graph_policy_4090/REPORT.md) · [Request horizon measurements](../research/vela_v2_sglang_capture_horizon_4090/REPORT.md)

#### Bounded text K/V and Roofline verification

Pass `--text-kv-pool-tokens 16384` or set `VELA_SGLANG_TEXT_KV_POOL_TOKENS=16384` to reserve that many accepted draft text rows per worker. The worker allocates the pool before SGLang profiles free device memory and omits the stock per-target-slot draft K/V charge. The pool contains only text K/V. Overflow rows stay on the host in the original dtype and order. The worker stages the full causal text history during proposals and can move a spilled chunk back when enough slots become free. `text_kv_bytes` reports live text K/V across both devices, `text_kv_pool_bytes` reports reserved storage, and `text_kv_spill_bytes` reports live host spill. The engine also reports target capacity and proposal graph staging bytes.

Pass `--verify-roofline-ridge-rows "$RIDGE_ROWS"` or set `VELA_SGLANG_VERIFY_ROOFLINE_RIDGE_ROWS` to the measured target verification row ridge for the device and runtime. The worker keeps the full block at or below the ridge. Above it, the worker prefers four total rows per request when that fits and otherwise prefers three. Both widths include the anchor and require a longer draft block. For plugin-owned graphs use direct Triton, disable built-in target graphs, and set `--compact-target-graph-batches` to the physical batch sizes to capture. Both compact and full-width graphs capture their exact active rows on first use. Full-width graphs use native SGLang acceptance and commit. If neither compact graph shape is available, the worker keeps full width. Without a graph configuration the worker packs the short bucket for eager verification. The scheduler reports the selected widths, actual target row counts and graph capture and replay counts. GPU measurements are needed for capacity and throughput comparisons.

`--verify-roofline-mixed-ema` enables request-local offers of zero, three or five draft slots above the ridge, subject to the remaining row budget and the draft block size. The worker updates an EMA of verified acceptance and periodically probes requests with low acceptance. Every request gets a target anchor. The proposal forward runs only for requests with a positive offer, and a batch with all zero offers uses native one-token decode. Mixed batches use compact target graphs when a shape is available and eager compact verification otherwise. The `verify_budget.roofline.mixed_ema` telemetry records cohort widths, skipped requests, executed draft forwards and probes. `--verify-roofline-ar-fallback` exposes the native one-token path as a batch policy when the shortest speculative bucket exceeds the ridge.

With a Roofline policy and page-summary routing, `--verify-roofline-visual-entropy` (or `VELA_SGLANG_VERIFY_ROOFLINE_VISUAL_ENTROPY=1`) assigns spare fourth rows to requests with the highest normalized softmax entropy over selectable page scores. The router reuses the prefill and refresh scores and publishes the request scalars in one batched host transfer per update. For a physical batch of size `B`, the mixed bucket uses exactly `RIDGE_ROWS` when `3B < RIDGE_ROWS < 4B`, both widths fit the draft and enough requests have positive entropy. Otherwise the uniform-width policy applies. Request reordering can change which rows are verified while keeping the same graph key. The counter `verify_budget.roofline.decisions.entropy_mixed` records mixed allocations.

### vLLM V1 0.22.1 visual DFlash worker

The `vela_visual_kv` general plugin binds to the pinned official DFlash worker and uses its target sampler and rejection/commit flow. In the opt-in lane the worker loads the original DFlash weights through the Vela module, registers no draft layers in the target's native KV allocator, and keeps projected text K/V in request-owned caches. Target vision rows are selected on the original token axis, then mapped through the current target table. Rejection counts are applied before text projection, and each request's KV is cropped to the committed text prefix. The Vela draft proposal itself is eager and supports independent requests within a native batch. The target CUDA Graph policy is separately selectable. [Worker source](../vlm_dflash/serving/vllm_visual_worker.py) · [Official V1 DFlash proposer](https://github.com/vllm-project/vllm/blob/v0.22.1/vllm/v1/spec_decode/dflash.py)

Install the VelaDraft wheel in the vLLM 0.22.1 environment so every worker process sees the general plugin. Prepare a dispatch directory from a trusted local spatial DFlash checkpoint. The metadata stores its path and SHA-256 and uses the original tensors at worker load. A borrowed-visual adaptation should use the layer order and budget recorded during training.

```bash
python -m vlm_dflash.serving.vllm_visual_worker --checkpoint "$CHECKPOINT" \
  --target-layers 1 17 33 --visual-budget 128 --out "$VLLM_DISPATCH"
python -m vlm_dflash.serving.vllm_visual_worker --checkpoint "$CHECKPOINT" \
  --target-layers 1 17 33 --representation projected --out "$VLLM_PROJECTED"

python scripts/benchmark_native_visual_vllm.py --target "$TARGET" --source "$VAL_ROWS" \
  --images-dir "$IMAGES" --output "$RUNS/native-ar.json" --batch 2 --limit 4 --new-tokens 32
python scripts/benchmark_native_visual_vllm.py --target "$TARGET" --source "$VAL_ROWS" \
  --images-dir "$IMAGES" --output "$RUNS/native-visual.json" --draft "$VLLM_DISPATCH" \
  --batch 2 --limit 4 --new-tokens 32
python scripts/benchmark_native_visual_vllm.py --target "$TARGET" --source "$VAL_ROWS" \
  --images-dir "$IMAGES" --output "$RUNS/native-projected.json" --draft "$VLLM_PROJECTED" \
  --batch 2 --limit 4 --new-tokens 32
```

The projected arm uses the same worker and checkpoint with ordinary DFlash projection of image and text rows. The runner uses vLLM's greedy target, records output token arrays and native acceptance counters, and queries cache telemetry. The first integration scope is one unquantized Qwen3-VL replica with `FLASH_ATTN`, padded native DFlash, synchronous scheduling, and disabled prefix caching. The private cache requires actual prefill rows. If the stock runner skips proposal generation near its context limit, a request missing captured rows uses AR until re-prefill. Finished or preempted requests release their caches through the runner lifecycle. Control the conservative reservation with engine `max_model_len` and `max_num_seqs`, exposed by the benchmark as `--max-model-len` and `--batch`. Compare native block capacity and measured device memory separately from the private visual row count. [Paired native runner](../scripts/benchmark_native_visual_vllm.py)

Use `--draft-head-batch-size 16` when preparing a projected or borrowed dispatch to score up to 16 requests per frozen vocabulary-head call. `--draft-forward-batch-size 8` independently groups the draft backbone. Both sizes default to 1. The worker masks ragged rows and commits real KV per request. The profiler allows for temporary buffers, and telemetry reports calls and batch sizes. Add `--trace-logprobs 5` to the synchronous comparison to replay batched and single-request submissions after timing. The streaming harness also accepts `--trace-logprobs` and repeatable `--trace-session-id` for targeted diagnostics. [4090 native evidence and commands](../research/vela_v2_runtime_4090/REPRODUCE.md#native-engine-runs)

### HF live visual selection and verification mode

`VisualRoundConfig` reads target post-MRoPE Q/K from the same forward. The probe reduces the last committed query over its original visible keys. In a packed tree it follows the accepted ancestry, including an accepted sibling, and drops the other branches. The next draft may borrow the selected visual rows without another target pass. In a strict fallback the signal comes from the replayed query. [Visual observer](../vlm_dflash/serving/visual_round.py) · [Tree verifier](../vlm_dflash/target/proposal_tree.py)

Use `verification_mode_policy` to compare an independently calibrated tree budget against the linear width from the matching hardware profile. The measured tree path currently applies to a single greedy HF request. Strict token equivalence uses sequential verification. Packed verification with a margin guard is a performance experiment because BF16 shape changes can alter the target choice. [Mode profiles](../vlm_dflash/serving/calibrated_verification.py)
