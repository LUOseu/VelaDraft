# Serving bridge — first build (vLLM 0.22.1), strict gate not passed

## Status at a glance (2026-10-14, unchanged since)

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

Use a single full-attention target cache group on vLLM and direct, unquantized pools on SGLang. The proposer supplies its local text and noise and aligns its queries with the target cache's positional coordinates. For a padded local batch, bind Boolean `local_visibility` with shape `[batch, query_rows, local_kv_rows]`. Set it for real local context and the permitted positions of each noise block. Keep the scheduler's pages resident through the last read and bind again after the row order or mapping changes. Tests cover ragged DFlash forwards, pointer identity, shared prefixes, and CUDA Graph replay with updated metadata on representative layouts. Stock-engine registration, accepted-prefix handoff, and page lifetime under preemption or concurrent requests still require native-engine validation. [Binding tests](../tests/test_native_visual_kv.py)
