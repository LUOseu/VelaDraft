# VelaServe V3

VelaServe is a native SGLang worker for greedy multimodal DFlash serving. A PAVB draft reads image and video K/V from the target's resident pages and owns its text K/V. VelaRoute selects the visual pages for each round, and the 2D Roofline scheduler chooses how many draft tokens the target should verify. SGLang owns target execution, acceptance, and cache commit. [Worker](../vlm_dflash/serving/sglang_worker.py)

## Prepare a checkpoint

Use SGLang **0.5.23** on one NVIDIA CUDA device with a local, dense Qwen3-VL target and unquantized BF16 weights and K/V. Install this checkout in that environment so each worker can discover the `velaserve` plugin. The A6000 serving comparisons use Qwen3-VL-8B-Instruct and the **formal-g0** cross-head PAVB checkpoint. The mixed 164-step export is a diagnostic checkpoint. [Plugin registration](../pyproject.toml) · [Export format](serving-bridge.md)

```bash
export TARGET=/path/to/Qwen3-VL-8B-Instruct
export FORMAL_G0=/path/to/formal-g0/distilled_cross_head
export PORTABLE_DRAFT="$PWD/formal-g0-portable"
export SGLANG_DRAFT="$PWD/formal-g0-sglang"
export VISUAL_LAYERS=24,28,33

python -m pip install -e .
vlm-dflash export "$FORMAL_G0" --checkpoint ckpt_final.pt --out-dir "$PORTABLE_DRAFT"
python scripts/export_sglang_draft.py \
  --export "$PORTABLE_DRAFT" --out "$SGLANG_DRAFT" \
  --target "$TARGET" --visual-layer-ids "$VISUAL_LAYERS"
```

For a different PAVB checkpoint, use the trained zero-based target attention IDs in draft layer order. The native export preserves the checkpoint's separate hidden-state capture mapping. The converter verifies the target and processor fingerprints, checks model geometry and weight shapes, and records the mapping and weight SHA-256 in `bridge.json`. [Converter](../scripts/export_sglang_draft.py) · [Conversion checks](../vlm_dflash/export/sglang_bridge.py)

## Start a Triton engine

Set the plugin variables before creating the engine. This example uses an eight-row DFlash block with an anchor and seven proposed rows. It keeps target prefill eager, enables native decode and verification graphs, and allows compact Triton graphs for physical batch size one.

```bash
export SGLANG_PLUGINS=velaserve
export VELA_SGLANG_TARGET_LAYERS="$VISUAL_LAYERS"
export VELA_SGLANG_VISUAL_ROUTE=page-summary:32:33:64:8:0.8:cooldown
export VELA_SGLANG_VERIFY_ROOFLINE_2D=1
export VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES=1
export VELA_SGLANG_PROPOSAL_GRAPH_BATCHES=1
export VELA_SGLANG_PROPOSAL_GRAPH_TEXT=4096
export VELA_SGLANG_PROPOSAL_GRAPH_VISUAL=1216
export VELA_SGLANG_TEXT_KV_POOL_TOKENS=8192
```

Save the engine example as a Python file and run it in the pinned environment. [Engine options used by the benchmark](../scripts/benchmark_native_visual_sglang.py)

```python
import os

import sglang

if __name__ == "__main__":
    engine = sglang.Engine(
        model_path=os.environ["TARGET"],
        dtype="bfloat16",
        attention_backend="triton",
        sampling_backend="pytorch",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path=os.environ["SGLANG_DRAFT"],
        speculative_dflash_block_size=8,
        context_length=40960,
        max_running_requests=1,
        mem_fraction_static=0.72,
        page_size=16,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        disable_decode_cuda_graph=False,
        disable_prefill_cuda_graph=True,
        cuda_graph_config={
            "decode": {"backend": "full", "max_bs": 1, "bs": [1]},
            "prefill": {"backend": "disabled"},
        },
    )
    try:
        response = engine.generate(
            prompt="What is a token in a language model?",
            sampling_params={"temperature": 0.0, "top_k": 1, "max_new_tokens": 64},
        )
        print(response)
    finally:
        engine.shutdown()
```

For FlashInfer, set `attention_backend="flashinfer"` and unset `VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES`. This arm uses the native FlashInfer verifier, with full-width verification and exact one-token decode under 2D Roofline. Use `VELA_SGLANG_CAPTURE_ONLY=1` with `VELA_SGLANG_TARGET_LAYERS` unset to run the projected DFlash control with the Qwen3-VL capture hook. [Verifier dispatcher](../vlm_dflash/serving/_sglang_verify_budget.py) · [Capture-only worker](../vlm_dflash/serving/sglang_worker.py)

## Serving controls

| Control | Behavior |
| --- | --- |
| `VELA_SGLANG_VISUAL_ROUTE=page-summary:32:33:64:8:0.8:cooldown` | Selects a budget of `ceil(visual_tokens / 32)` from target layer 33, with 64-row logical pages, an eight-round refresh interval, and a cosine threshold of 0.8 under the cooldown policy. |
| `VELA_SGLANG_TEXT_ONLY_PREFILL=0` | Uses full-row auxiliary hidden-state capture for the prefill ablation. The default filters prefill capture to text rows in the eager-prefill borrowed worker. |
| `VELA_SGLANG_VERIFY_SPLITKV=0` | Uses stock Triton attention for target verification. VelaVerify is enabled by default for eligible nondeterministic CUDA Triton verification. |
| `VELA_SGLANG_VERIFY_ROOFLINE_2D=1` | Selects verification width using modeled context cost and online acceptance survival estimates. A periodic probe uses the best feasible wider graph only when optimistic acceptance predicts higher throughput at the current batch size and context length. |
| `VELA_SGLANG_VERIFY_ROOFLINE_2D_CONFIG` | Reads optional JSON cost overrides. The default `compact_min_saving_ms` is 0.05 ms at equal expected progress. |
| `VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES` | Admits the listed physical batch sizes to the compact Triton graph cache. The 2D controller reserves exact width-2 and width-4 slots and captures each admitted shape on first use. |
| `VELA_SGLANG_PROPOSAL_GRAPH_BATCHES` | Captures the borrowed proposal backbone on its first eligible call at each listed physical batch size. |
| `VELA_SGLANG_PROPOSAL_GRAPH_TEXT` and `VELA_SGLANG_PROPOSAL_GRAPH_VISUAL` | Set per-request graph capacities, with defaults of 4096 text tokens and 2048 visual slots. |
| `VELA_SGLANG_TEXT_KV_POOL_TOKENS` | Reserves accepted text K/V rows. A resident proposal can read the indexed pool directly. Overflow text can spill to host memory. |
| `VELA_SGLANG_PREFIX_CACHE_ENTRIES` and `VELA_SGLANG_PREFIX_CACHE_BYTES` | Bound the draft side cache when native RadixAttention is enabled. Set a positive entry limit to opt in. The default byte limit is 256 MiB. |
| `VELA_SGLANG_STATIC_ROUTE=1` | Reuses the first turn's page selection with the prefix cache. The default refreshes page selection for the live turn. |

VelaVerify shares each causal prefix tile across grouped query rows and merges split results using FP32 log-sum-exp state. Its backend reuses the same scratch pair across compatible layers. The pinned Triton integration stages the live prefix metadata before compact replay. [Kernel](../vlm_dflash/serving/_sglang_vela_verify_triton.py) · [Compact graph replay](../vlm_dflash/serving/_sglang_compact_verify_graph.py)

PAVB keeps a shared attention normalization across local text and borrowed visual values, then applies the learned bridge to the visual contribution. The router builds page envelopes from the target cache, and its tensor views follow each request's current page mapping. The target still stores its own image and video K/V, alongside the draft's text storage and route metadata. [PAVB](../vlm_dflash/serving/_sglang_pavb_model.py) · [Router](../vlm_dflash/serving/_sglang_visual_route.py) · [Visual KV bindings](../vlm_dflash/serving/native_visual_kv.py)

When the prefix cache is enabled, the tokenizer hashes the processed visual tensors, prompt offsets, and multimodal position metadata on a bounded worker pool before sending the request to the scheduler. The scheduler reads the certificate, binds it to the caller's Radix cache namespace, and uses the exact token prefix to locate a side-cache entry. Requests without a verified certificate bypass shared prefix reuse. Cached side entries hold text K/V and visual page summaries while the target retains the visual pages. [Tokenizer certificate](../vlm_dflash/serving/_sglang_mm_identity.py) · [Prefix cache](../vlm_dflash/serving/_sglang_prefix_cache.py)

To reuse a dialogue prefix, set `disable_radix_cache=False` in the engine and `VELA_SGLANG_PREFIX_CACHE_ENTRIES=16` in the environment. Send turns as requests with the complete shared history and the same media identity. The side cache validates the native prefix against text and multimodal identity, then restores draft text and route metadata. When the snapshot is missing, the worker rematches the longest usable prefix before prefill. For a native reference client that records the media digest and cache salt, see the campaign harness. [Prefix cache](../vlm_dflash/serving/_sglang_prefix_cache.py) · [Dialogue harness](../scripts/velaserve_suite/runtime.py)

Inspect SGLang's server info for `velaserve.draft_visual_kv_bytes`, `borrowed_pages_alias_target_storage`, text K/V pool and spill counters, `proposal_graph` replay and fallback counts, and `verify_budget` width decisions. Prefix reuse traces also report hit and eviction counts. [Telemetry implementation](../vlm_dflash/serving/sglang_worker.py)

## Verified A6000 gates

In the idle single-layer kernel sweep at a 32,768-token prefix, B=1, and W=8, VelaVerify took **209.920 µs** at **639.532 GB/s** effective K/V bandwidth. This was **0.8761×** the paired one-row Triton AR latency. Across nine paired cases the largest absolute difference against the FP32 reference was **0.00014303**. The 16 page-envelope cases were bit-exact and measured **3.21–5.71×** the speed of the Torch path. These are operator measurements. [Gate runner](../scripts/velaserve_suite/gates.py)

The following prior serving gates used one A6000, clip 316, concurrency one, and a fixed 128-token diagnostic generation with EOS ignored. The draft was formal-g0. Decode throughput equals the number of output intervals divided by elapsed time from first to last output. TTFT and E2E include video preprocessing.

| Arm | Visual tokens | Decode tok/s | TPOT ms | TTFT s | E2E s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Triton AR | 16,384 | 32.751 | 30.534 | 30.990 | 34.868 |
| Triton VelaServe | 16,384 | 50.296 | 19.882 | 27.902 | 30.427 |
| FlashInfer AR | 16,384 | 33.924 | 29.478 | 22.891 | 26.635 |
| FlashInfer VelaServe | 16,384 | 45.719 | 21.873 | 37.233 | 40.011 |
| Triton AR | 32,768 | 27.633 | 36.189 | 59.924 | 64.520 |
| Triton VelaServe | 32,768 | 40.649 | 24.601 | 66.005 | 69.129 |
| FlashInfer AR | 32,768 | 29.457 | 33.948 | 51.966 | 56.277 |
| FlashInfer VelaServe | 32,768 | 43.751 | 22.856 | 125.748 | 128.651 |

For the separate 32,768-token dialogue gate, VelaServe reused **99.8359%, 99.8135%, and 99.8505%** of prompt tokens on turns 2–4. The selection digest changed on each turn. All four requests recorded **0 bytes** of draft-private visual K/V. The native metrics remain specific to these clip and engine configurations. [Dialogue benchmark](../scripts/velaserve_suite/run_suite.py)

## Reproduce the serving gate

Prepare the official Video-MME annotation parquet and the matching `316.mp4` in a local directory. Run the harness from the repository root with the target and native draft paths defined above. The engine options file pins the backend, page size, and capture shape.

```bash
cat > triton-gate-engine.json <<'JSON'
{
  "attention_backend": "triton",
  "page_size": 16,
  "sampling_backend": "pytorch",
  "cuda_graph_config": {
    "decode": {"backend": "full", "max_bs": 1, "bs": [1]},
    "prefill": {"backend": "disabled"}
  }
}
JSON

python scripts/benchmark_native_visual_sglang.py \
  --target "$TARGET" --draft "$SGLANG_DRAFT" --arm borrowed \
  --video-mme "$VIDEO_ANNOTATIONS" --videos-dir "$VIDEO_DIR" \
  --video-id 316 --video-description --video-decoder decord \
  --video-resize-alignment-32 --video-height 256 --video-width 512 --video-frames 512 \
  --target-graph --verify-roofline-2d --compact-target-graph-batches 1 \
  --visual-route page-summary:32:33:64:8:0.8:cooldown \
  --proposal-graph-batches 1 --proposal-graph-text 4096 --proposal-graph-visual 1216 \
  --text-kv-pool-tokens 8192 --speculative-tokens 7 --engine-options triton-gate-engine.json \
  --concurrency 1 --requests 1 --warmup 1 --repeats 1 --new-tokens 128 --ignore-eos \
  --max-model-len 40960 --max-num-seqs 1 --gpu-memory-utilization 0.72 --timeout 300 \
  --output gate-triton-vela-32768.json
```

Set `--video-frames 256` for the 16,384-token geometry. For an AR control use `--arm ar` and omit the draft, routing, proposal, and verifier options. For FlashInfer change the backend in the engine options file and omit the compact graph option. Keep the prompt, frame selector, geometry, output cap, and other runtime settings matched. [Benchmark harness](../scripts/benchmark_native_visual_sglang.py)

## Phase 6 evaluation

The primary comparison uses formal-g0 for every VelaServe arm. The diagnostic mixed 164-step export has its own checkpoint identity. The campaign uses natural EOS with a declared output cap, records native output lengths, and verifies prompt and media identity in matching comparisons. [Workload manifest generator](../scripts/velaserve_suite/workloads.py) · [Output and timing audit](../scripts/velaserve_suite/aggregate.py)

| Table | Workload | Measures |
| --- | --- | --- |
| 1 | Held-out long-response images at concurrency 1, 4, 8, 16, 32, and 64 | Throughput, TTFT, TPOT, output length, and completion coverage |
| 2 | Four real clips at 16,384, 32,768, and 65,536 visual tokens, plus concurrency 2 and 4 at 16,384. The vLLM sweep covers 16,384 and 32,768. | Decode and E2E throughput, per-stage time, latency, and memory |
| 3A | Cold and warm official Video-MME dialogue turns and a four-user burst at 16,384 and 32,768 visual tokens | Cached tokens, client E2E, engine service, prefill and decode timing, and official answer accuracy |
| 3B | Four analytical dialogue turns and a warm four-user burst on the same clips and visual lengths | The same serving measurements plus response lengths and dynamic versus static route digests |
| 4 | 8,192- and 16,384-token video traffic at concurrency 4, 8, and 12 | KV capacity, retractions, tail latency, SLO goodput, and component ablations |

The 16K and 32K Table 2 comparisons and the Table 3B comparisons run one video engine at a time on the same host. Table 3A replays the audited VelaServe arms on that isolated queue. Table 3B uses actual natural-EOS Triton AR replies as the common input history for every engine, with a cap of 128 new tokens. The harness records client E2E independently from native scheduler service, and records GPU prefill events when an individual SGLang request can be timed directly. [Isolated runner](../scripts/velaserve_suite/sprint8.py) · [Native timing](../scripts/velaserve_suite/native_timing.py)

### Long-response image throughput

Content tokens per second for 96 matched held-out images at each concurrency on one A6000. All measured requests completed with natural EOS or the 128-token cap.

| Concurrency | Triton AR | FlashInfer AR | vLLM AR | Projected DFlash | Prior VelaServe | VelaServe with feasible probing |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 31.94 | 32.34 | 38.02 | 48.70 | 44.61 | 46.31 |
| 4 | 95.58 | 93.06 | 123.04 | 120.61 | 114.63 | 115.17 |
| 8 | 145.41 | 145.48 | 198.25 | 168.80 | 156.94 | 166.71 |
| 16 | 202.88 | 200.49 | 283.66 | 218.50 | 205.07 | 212.34 |
| 32 | 252.93 | 261.03 | 357.47 | 233.15 | 226.53 | 240.64 |
| 64 | 280.77 | 283.35 | 391.56 | 242.69 | 246.30 | 258.06 |

The refreshed C=32 and C=64 cases recorded zero periodic full-width probes at physical batch sizes of 32 or larger. Their throughput reached 95.14% and 91.91% of Triton AR, and 103.21% and 106.34% of Projected DFlash. The C=1 rerun made the same number of exact-AR and full-width decisions as the prior primary run. Its rate is a repeat measurement of the same width policy.

### Isolated real-video decode throughput

These are median per-request native decode rates in tokens per second across four Video-MME clips. Each arm ran separately on one A6000. All 96 measured requests carry ordered native scheduler timing.

| Visual tokens | Concurrency | Triton AR | FlashInfer AR | vLLM AR | Projected DFlash | VelaServe Triton | VelaServe FlashInfer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 1 | 32.99 | 34.06 | 36.03 | 21.21 | 45.33 | 47.30 |
| 16,384 | 2 | 20.32 | 21.62 | 25.03 | 14.93 | 21.60 | 25.29 |
| 16,384 | 4 | 8.02 | 9.26 | 13.55 | 6.02 | 8.05 | 9.95 |
| 32,768 | 1 | 27.90 | 29.72 | 31.77 | 13.16 | 39.90 | 40.97 |

At 32K C=1, median client TTFT was 15.22 s for vLLM AR, 34.35 s for VelaServe FlashInfer, and 46.13 s for VelaServe Triton. The two VelaServe arms allocated 114,064 target K/V slots each. Projected DFlash allocated 106,768.

Use `python scripts/velaserve_suite/run_suite.py --manifest` to list the exact arms and workloads. The same runner accepts `--table`, `--arm`, and `--plan-only` with the local asset paths. Aggregate the collected receipts with `python scripts/velaserve_suite/aggregate.py RAW_DIR OUT_DIR --manifest MANIFEST_JSON`. [Runner options](../scripts/velaserve_suite/run_suite.py) · [Aggregator](../scripts/velaserve_suite/aggregate.py)

<!-- PHASE6_RESULTS_START -->
The flagship run used one A6000 per arm, Qwen3-VL-8B-Instruct, and the verified formal-g0 draft. It resolved **181 workload cases across 22 table-arm runs**. **176 completed**, and five 64K cases recorded CUDA memory limits. The vLLM video sweep covered 16K and 32K. Each workload cell was measured once.

### Image concurrency

Output throughput counts content tokens per second across 96 natural-EOS requests, with a 128-token maximum.

| Concurrency | Triton AR | FlashInfer AR | vLLM 0.22.1 | Projected DFlash | VelaServe |
| --- | --- | --- | --- | --- | --- |
| 1 | 31.94 | 32.34 | 38.02 | 48.70 | 44.61 |
| 4 | 95.58 | 93.06 | 123.04 | 120.61 | 114.63 |
| 8 | 145.41 | 145.48 | 198.25 | 168.80 | 156.94 |
| 16 | 202.88 | 200.49 | 283.66 | 218.50 | 205.07 |
| 32 | 252.93 | 261.03 | 357.47 | 233.15 | 226.53 |
| 64 | 280.77 | 283.35 | 391.56 | 242.69 | 246.30 |

The C=16 retry used compact CUDA replay after the packed-query fix. At C=32 and C=64, the default controller ran **134** and **111** width-1 rounds, all on native CUDA graphs. The optional measured draft-cost calibration at the same checkpoint yielded **233.33 tok/s** at C=32 and **253.14 tok/s** at C=64. It reduced C=16 throughput from 205.07 to 195.61 tok/s. The primary table uses the default cost model.

For a calibrated deployment, pass the JSON cost model using `VELA_SGLANG_VERIFY_ROOFLINE_2D_CONFIG` together with `VELA_SGLANG_VERIFY_ROOFLINE_2D=1`. The evaluated JSON was:

```json
{
  "draft_ms": 5.708250741163889,
  "draft_ms_per_request": 0.4851690689722697
}
```

### Real video at concurrency 1

The table reports client decode tok/s after first-token receipt. Native scheduler values, client wall-throughput, and prefill measurements are in the audited benchmark bundle.

| Visual tokens | Triton AR | FlashInfer AR | vLLM AR | Projected DFlash | VelaServe Triton | VelaServe FlashInfer |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 32.69 | 33.86 | 36.12 | 21.05 | 44.47 | 46.12 |
| 32768 | 27.67 | 29.35 | 31.79 | 13.16 | 38.05 | 39.01 |

At 64K and memory fraction 0.72, all four measured clips hit CUDA OOM for each SGLang AR arm and Projected DFlash. VelaServe Triton completed `316.mp4` at **30.41 native decode tok/s** and hit CUDA OOM on the other three clips. VelaServe FlashInfer hit CUDA OOM during vision-encoder warmup.

### Warm shared-prefix video dialogue

Native engine service is the median across six warm turns per context. The minimum burst hit fraction applies across eight post-dialogue requests per arm and context.

| Visual tokens | Arm | Warm engine service p50 ms | Min burst prefix hit |
| --- | --- | --- | --- |
| 16384 | triton-ar | 322.00 | 99.52% |
| 16384 | vllm-ar | 89.56 | 99.52% |
| 16384 | vela-triton | 253.10 | 99.52% |
| 16384 | vela-static | 415.71 | 99.52% |
| 32768 | triton-ar | 516.72 | 99.75% |
| 32768 | vllm-ar | 449.41 | 99.75% |
| 32768 | vela-triton | 543.34 | 99.75% |
| 32768 | vela-static | 445.43 | 99.75% |

The dynamic route selected three or four distinct page digests per dialogue. The static route kept one digest per dialogue. Both used **0 B of draft visual KV**. GPU prefill readings and client E2E are stored alongside the native timings.

### KV stress at 16K and concurrency 12

Every arm completed 24 requests. The 30 s TTFT and 100 ms client TPOT SLO yielded zero goodput for each arm in this stress case.

| Arm | KV slots | Peak waiting | Preemptions | Client p99 (s) | Output tok/s | SLO req/s |
| --- | --- | --- | --- | --- | --- | --- |
| triton-ar | 125680 | 5 | 0 | 170.14 | 10.82 | 0.00 |
| projected | 106768 | 7 | 0 | 212.56 | 10.04 | 0.00 |
| vela-triton | 114064 | 6 | 0 | 206.66 | 10.37 | 0.00 |
| vela-no-verify | 114064 | 6 | 0 | 218.54 | 9.48 | 0.00 |
| vela-no-route | 114064 | 6 | 0 | 208.69 | 10.26 | 0.00 |
| vela-no-schedule | 114064 | 6 | 0 | 204.79 | 10.53 | 0.00 |
| vela-no-text-prefill | 114064 | 6 | 0 | 197.71 | 10.73 | 0.00 |

The publication bundle includes the complete workload tables, source hashes, native measurements, CUDA OOM evidence, and SVG/PNG figures. The 164-step mixed checkpoint appears in the separate Phase 5 diagnostic.
<!-- PHASE6_RESULTS_END -->
