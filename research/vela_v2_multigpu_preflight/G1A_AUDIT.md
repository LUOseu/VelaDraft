# G1-A native verifier audit

The frozen A800 panel covers 32 ChartQA images, greedy generation capped at 128 tokens, one native request at a time, and seven proposals per DFlash round. The archived vLLM 0.22.1 outputs give 17/32 exact matches in each of the three completed draft paths. All three paths share the 15 first-disagreement locations. The mean matched prefix on those requests is 58.30% of the full AR continuation. The archive provides token IDs and native verification counts. Native scores and a strict pair require new collection. [A800 preflight report](REPORT.md)

## Recompute the archived BF16 differences

Run from the repository root. Choose an output directory for the separate audit artifacts.

```bash
raw=research/vela_v2_multigpu_preflight/raw/competitors
edr="$raw/edr-smoke/competitors/dflash_edr/eval-dev-final"
mmflash="$raw/mmflash-smoke/competitors/specforge_mmflash/eval-dev-final-pjtx76j9"
projected="$raw/vela-projected-native/native-a2hmm7_s"
frozen="$edr/inputs.json.gz"
out=$(mktemp -d /tmp/vela-g1a.XXXXXX)
archived=(--input "$frozen" --ar "$edr/ar.json.gz"
  --spec "dflash_edr=$edr/sd.json.gz"
  --spec "specforge_mmflash=$mmflash/sd.json.gz"
  --spec "vela_projected=$projected/sd.json.gz")
python scripts/audit_native_verifier.py compare "${archived[@]}" --output "$out/archive.json"
```

## Collect the native lanes

Set `ENGINE_PY` to the vLLM 0.22.1 Python interpreter on the GPU host. Set `EDR_DRAFT`, `MMFLASH_DRAFT` and `PROJECTED_DRAFT` to the corresponding original native draft directories. If the original paths moved, append `--target` and `--images-dir` to the collection arguments. The runner checks every selected image's SHA-256, hashes the target and draft safetensors, and retains exact engine-emitted prompt and continuation IDs. A smoke run can select one request using `--sample-id chartqa-val-28`.

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
collect=("$ENGINE_PY" scripts/audit_native_verifier.py collect --input "$frozen")
arms=(dflash_edr specforge_mmflash vela_projected)
drafts=("$EDR_DRAFT" "$MMFLASH_DRAFT" "$PROJECTED_DRAFT")
for mode in vllm-bf16 vllm-fp32; do
  trace=()
  if [[ "$mode" == vllm-bf16 ]]; then trace=(--trace-top-k 5); fi
  "${collect[@]}" --mode "$mode" "${trace[@]}" --output "$out/$mode-ar.json"
  for index in "${!arms[@]}"; do
    arm="${arms[$index]}"
    "${collect[@]}" --mode "$mode" --arm "$arm" --draft "${drafts[$index]}" \
      "${trace[@]}" --output "$out/$mode-$arm.json"
  done
done

evidence=(--ar-replay "$out/vllm-bf16-ar.json" --strict-ar "$out/vllm-fp32-ar.json")
for arm in "${arms[@]}"; do
  evidence+=(--spec-replay "$arm=$out/vllm-bf16-$arm.json"
    --strict-spec "$arm=$out/vllm-fp32-$arm.json")
done
python scripts/audit_native_verifier.py compare "${archived[@]}" "${evidence[@]}" \
  --require-strict --output "$out/g1a.json"
```

The BF16 control uses the archived FlashAttention verifier and proposal width. The FP32 lane uses FlexAttention for the target and bidirectional draft while fixing vLLM's FP32 matmul precision and disabling TF32. The runner records the actual worker dtype, KV dtype, and attention implementations. A startup failure is retained in the arm receipt. [vLLM 0.22.1 FlexAttention backend](https://github.com/vllm-project/vllm/blob/v0.22.1/vllm/v1/attention/backends/flex_attention.py)

If the pinned FP32 path cannot start, `--mode sglang-deterministic` runs SGLang 0.5.23 with deterministic Triton attention and the Qwen3-VL DFlash capture adapter. It translates stock vLLM draft configuration in a temporary directory and reuses the same weights. For an already converted VelaServe borrowed checkpoint, pass `--draft-format sglang --visual-target-layers <layers>`. A SGLang result establishes parity for the selected SGLang paths. vLLM batch invariance is documented for compute capability 9.0 and above. [vLLM batch invariance](https://docs.vllm.ai/en/v0.22.1/features/batch_invariance/#hardware-requirements) · [SGLang deterministic replay precedent](../vela_v2_sglang_video_deterministic_4090/REPORT.md)

## Read the evidence

- `first_difference.output_offset` is zero-based. `partial_match` divides the exact common prefix length by the full native AR continuation length. An earlier stop has a missing token ID on that side.
- The BF16 margin uses the top two raw native AR log probabilities at that exact output offset. The common log-softmax normalization cancels when taking their difference. A score replay must reproduce that arm's complete prompt and continuation IDs. The report retains both arms' native candidate IDs and scores when available, plus the gap to the other arm's chosen token when that candidate was returned.
- The repetition screen flags at least eight contiguous copies of a pattern of one to 16 token IDs. New engine receipts also check the tokenizer's unknown ID and literal `<unk>`. Archived outputs carry token repetition evidence and have no tokenizer check unless a matched replay supplies it.
- If FP32 still disagrees, collect each affected request again with `--sample-id ID --state-at ID=OFFSET` on both AR and the affected draft. Pass the resulting receipts via `--strict-ar-replay` and `--strict-spec-replay ARM=PATH` to a fresh comparison report. The audit records the actual 3D coordinate at the predicting input row, target KV block table and write slots, and sampled first/last layer K/V fingerprints after the forward. This evidence helps isolate position and rollback issues. The fingerprint covers the previous logical page of context and the current write rows. The SGLang fallback reports in-worker state tracing as unavailable.
- `--require-strict` requires exact native output IDs with valid prompts and real DFlash rounds on all 32 requests for each named arm. Narrow BF16 margins and clean strict pairs inform attribution under the observed controls. The report leaves root-cause attribution open and contains no throughput measurements.

## November 29 A800 BF16 replay

The vLLM 0.22.1 BF16 AR replay matched all 32 archived prompt and continuation token arrays. Native raw log probabilities cover all 15 archived first-disagreement positions. Six reference Top-2 margins were ties and the largest was 0.25. The released step-75,000 Projected DFlash checkpoint reproduced all 32 speculative continuations from each of the three archived arms. On its 15 disagreements with AR, the speculative-side Top-2 margins include nine ties and have a maximum of 0.25. [AR replay](raw/g1-a800-20261129/audit/vllm-bf16-ar.json) · [Archive and margins](raw/g1-a800-20261129/archived-bf16-with-native-ar-margins.json) · [Released draft replay](raw/g1-a800-20261129/audit/vllm-bf16-projected_step75000.json)

The step-75,000 checkpoint matched AR on all 32 prompts and continuations in the paired FP32 FlexAttention run, with 1,593 native DFlash verification rounds. Target, target KV and draft dtypes were all FP32, both TF32 switches were disabled, and the source draft hashes matched across precision modes. Both FP32 arms skipped maximum-resolution synthetic encoder memory profiling, with the frozen image processing and sampler controls intact. The comparison changes precision and attention backend together. [Paired audit](raw/g1-a800-20261129/projected-step75000-paired-audit.json) · [FP32 AR receipt](raw/g1-a800-20261129/audit/vllm-fp32-ar.json) · [FP32 DFlash receipt](raw/g1-a800-20261129/audit/vllm-fp32-projected_step75000.json)
