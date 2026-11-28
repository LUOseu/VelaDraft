# Reproducing the VelaDraft V2 runtime pilot

Use the same local Qwen3-VL-8B target, image-grouped train/validation split and published DFlash checkpoint from the first campaign. `CONFIG`, `PREPARED`, `CHECKPOINT` and `RUNS` identify those paths. Use a fresh output file for each run. [Input preparation](../vela_v2_4090/REPRODUCE.md) · [Measured source and input hashes](raw/runtime_provenance.json.gz)

## Tree verification and live readout

The reported runs use CUDA 0, Eager/SDPA target attention and a maximum of 12 physical tree rows with branch factor 2. A nonzero return from the tree benchmark flags a paired token disagreement. The JSON preserves the actual result.

```bash
python scripts/benchmark_proposal_tree.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$CHECKPOINT" --output "$RUNS/qwen3vl8b_tree16.json" --device cuda:0 \
  --max-nodes 12 --branch-factor 2 --strict-margin 0.25 \
  --limit 16 --new-tokens 32 --warmup 1 --repeats 2 --set target.attn_implementation=sdpa
python scripts/benchmark_proposal_tree.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$CHECKPOINT" --output "$RUNS/qwen3vl8b_tree_visual16.json" --device cuda:0 \
  --max-nodes 12 --branch-factor 2 --strict-margin 1.0 \
  --limit 16 --new-tokens 32 --warmup 1 --repeats 1 --visual-layers 24 32 \
  --visual-top-k 32 --set target.attn_implementation=sdpa
python scripts/benchmark_proposal_tree.py --config "$CONFIG" --dataset-run "$PREPARED" \
  --checkpoint "$CHECKPOINT" --output "$RUNS/qwen3vl8b_tree_calibration.json" --device cuda:0 \
  --split data --capture-calibration --max-nodes 12 --branch-factor 2 --strict-margin 1.0 \
  --limit 8 --new-tokens 24 --warmup 1 --repeats 1 --visual-layers 24 32 \
  --visual-top-k 32 --set target.attn_implementation=sdpa
```

Set `--capture-decision-trace` for an independent diagnostic run to retain the actual target choices and top logits. Use sequential target verification when the run needs strict greedy equality.

```bash
common=(--live-visual-rounds --verification-mode sequential --config "$CONFIG" \
        --dataset-run "$PREPARED" --checkpoint "$CHECKPOINT" --calibration 8 --profile-images 4 \
        --profile-repeats 2 --limit 16 --new-tokens 32 --visual-top-k 32 --visual-sinks 2 \
        --visual-layer-ids 24 32 --device cuda:0)
python scripts/benchmark_adaptive_verification.py "${common[@]}" \
  --output "$RUNS/qwen3vl8b_adaptive_live.json"
python scripts/benchmark_adaptive_verification.py "${common[@]}" --profile-include-round-overhead \
  --output "$RUNS/qwen3vl8b_adaptive_live_round_cost.json"
python scripts/benchmark_adaptive_verification.py "${common[@]}" --compare-round-overhead \
  --warmup 1 --repeats 2 --output "$RUNS/qwen3vl8b_adaptive_paired_cost.json"
```

The second profile adds the median calibration estimate of non-target wall time, obtained by subtracting target prefill and verifier time and dividing by the actual verification rounds. Calibration and validation use disjoint images. Tiny CPU mode-switch measurements use an independently measured profile and a distinct prompt. [CPU profile and rollout](raw/mode_switch_cpu.json.gz)

## Native engine runs

See the pinned vLLM and SGLang worker installation commands. Run native AR and draft arms in separate processes with identical target files, image bytes, deterministic sampling settings, context limits and scheduler configuration. Archive exact token arrays and actual native admission and worker cache telemetry. The prepared vLLM dispatch metadata records the source checkpoint hash. The SGLang conversion receipt also records the unmodified weight hash. [Engine launcher instructions](../../docs/serving-bridge.md)

The three-arm 4090 batch smoke used vLLM 0.22.1 with `VLLM_USE_FLASHINFER_SAMPLER=0` in every process. The default FlashInfer profiler path requested Ninja on that instance. Use `--limit 4 --batch 2 --new-tokens 32 --warmup 1 --repeats 1 --min-pixels 65536 --max-pixels 1048576` and the same image-grouped validation data. Use fresh output paths. The saved logs identify CUDA, sampler, prefill, target cache and proposal initialization.

For the streaming smoke, use the same images, model paths and sampler environment with `scripts/benchmark_native_visual_vllm_load.py`. Pass `--limit 4 --requests 4 --concurrency 1 2 --max-num-seqs 2 --new-tokens 32 --warmup 2 --repeats 1 --poisson-rps --burst-size 0 --min-pixels 65536 --max-pixels 1048576`. Run each arm in a fresh process with a separate output path. The batch and streaming cases each use their own native AR token reference.

The operator and handoff tests run separately from the engine. The CUDA records here cover both worker fixtures, device cache ranges, projected and borrowed proposal geometry, the HF verifiers, visual readout, and sharded-training parity. [Final CUDA XML](raw/native_v2_final_cuda.xml.gz)

## Recompute the archived summaries

```bash
cd research/vela_v2_runtime_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-v2-runtime-summary.json
cmp summary.json /tmp/vela-v2-runtime-summary.json
```
