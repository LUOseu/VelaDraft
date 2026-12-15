# P-EAGLE

**Experimental.** Train a parallel drafter offline on single-image,
single-turn examples with a frozen Qwen2.5-VL-3B-Instruct or dense
Qwen3-VL-8B-Instruct target. The drafter proposes several tokens in
one pass. The reference evaluator checks them one at a time against
greedy target decoding. Both recipes support CUDA and CPU. Online
training, NPU execution and parallel verification are unsupported.

## Run the smoke recipes

Choose the config that matches the checkpoint. Both use one draft layer,
eight anchors and four predictions. Both targets have 36 text layers.

| Frozen target | Config | Draft heads | Evidence |
| --- | --- | ---: | --- |
| Qwen2.5-VL-3B-Instruct | [3B](../../configs/smoke_peagle.yaml) | 16 | [GPU smoke](#recorded-gpu-smoke) |
| Qwen3-VL-8B-Instruct | [8B](../../configs/smoke_peagle_qwen3_vl_8b.yaml) | 32 | [GPU smoke with findings](#qwen3-vl-8b-instruct) |

The 8B recipe sets the image bounds to 4,096–131,072 pixels for a
4–128 visual token budget with 16-pixel patches and 2×2 merging. The
target handles DeepStack and interleaved multimodal positions. The
drafter uses 1D RoPE. Capture saves both the input embedding table and
the independent output head for the 8B teacher. Use fresh features and
a separate checkpoint directory whenever you change targets.

Set `TARGET` to a local target checkpoint and `IMAGES_DIR` to the image
root. Set `DATA_JSONL` to a [single-image dataset](../data.md) with a
`split` field on every row. The recipe uses 64 `train` images and 16
disjoint `val` images. Choose a fresh run directory.

```bash
# Set RECIPE=smoke_peagle for Qwen2.5-VL-3B.
RECIPE=smoke_peagle_qwen3_vl_8b
RUN=runs/"$RECIPE"
vlm-dflash train --config "configs/$RECIPE.yaml" --mode offline --steps 128 \
  --target "$TARGET" --dataset "$DATA_JSONL" --images-dir "$IMAGES_DIR" --run-dir "$RUN"
vlm-dflash eval "$RUN" --verification sequential --parallel-diagnostic 0 \
  --checkpoints ckpt_final.pt --record-acceptance-events
vlm-dflash export "$RUN"
```

Check `token_exact=True` on a nonempty validation split. This checks the
verifier. A verifier can match every output token while rejecting every
proposal. To measure the draft's contribution, inspect
`al_draft_tokens_per_round` and `target_forward_calls` together.

To reuse a capture, pass `--features /path/to/features` to `train` with
a new run directory. Use the same target, data split and captured layers.
The feature manifest must record `stores_final_hidden=true`,
`schema_version=1` and `num_multi_turn=0`. Recapture if these fields are
missing. The drafter visual check reads `swap_pair.pt` from that feature
directory. If the file is missing, `train/visual_path_check.json` records
a skipped check. Count a visual check as passed only when `passed` is true.

Reload the native VelaDraft export from the same working directory.
For the 3B example, use `runs/smoke_peagle/export` instead.

```python
from vlm_dflash.export.hf import load_export

draft, metadata = load_export("runs/smoke_peagle_qwen3_vl_8b/export")
assert metadata["method"] == "peagle"
```

The target supplies the frozen vocabulary weights at inference. This
recipe covers greedy sequential verification only. Serving integrations,
upstream checkpoint interchange and throughput measurements are outside
its scope.

## Check each prediction position

Run this optional diagnostic from the repository root after training.
For an external capture, add the same `--features` directory used for training.

```bash
python -m scripts.diag_peagle_slots "$RUN" --device cpu
```

The [diagnostic](../../scripts/diag_peagle_slots.py) compares `ckpt_init.pt`
and `ckpt_final.pt` on the same captured features. It checks the target
identity, feature digest and training plan before scoring. It samples up to
four evenly spaced prefixes per record with a full supervised continuation.
Short records without an eligible prefix are counted separately. It reads
the full store, even if training used a smaller slice. It does not load
the target model or run generation.

Inspect `before.slots` and `after.slots` in the JSON output. At each
one-based position, `correct` counts matches with the teacher's top choice.
`mode_baseline_correct` counts how often a constant guess of the draft's
most frequent token would match on those same prefixes. A slot with
`constant_top1=true` can still have lower KL and some correct answers.
The 8B example below shows this effect. These are teacher-forced checks.
Actual acceptance also depends on every earlier proposal in the round.

## What the model learns

Both configs select target block outputs `[1, 17, 33]` in that order
(zero-based). The captured states carry the target's visual context.
Keep `capture.store_final_hidden: true` so the trainer can reconstruct
the teacher distribution.

The default `drafter.num_anchors: 8` samples up to eight distinct prefixes
per image. Reduce this value to lower memory use. Set
`drafter.num_hidden_layers: 2` to add a second decoder layer without
changing the three target layers.

For an observed token at position `a`, the draft pairs each prefix token
`x[i]` with the preceding target features `h[i-1]`. With `block_size: 5`,
the last observed token anchors **four** predictions. The first uses the
observed input. The other three share a learned mask embedding and a
learned hidden vector. A causal attention mask keeps future inputs out
of each prediction.

For offset `k = 1..4`, the target's frozen output head projects the final
post-normalization state at `a+k-1`. The trainer minimizes forward
`KL(teacher || draft)` for token `a+k` over consecutive assistant positions.
Image and padding positions receive no loss. See the
[upstream audit](../upstream/peagle.md) for the recipe differences.

## Validation scope

The [CPU overfit test](../../tests/test_peagle_training.py) uses the same
text prefix with two different sets of synthetic visual features. It
checks that both rows learn all four predictions and that reloading the
draft weights preserves logits. The [decoder tests](../../tests/test_peagle_decode.py)
compare tokens and cached prefix features against Hugging Face generation
on tiny Qwen2.5-VL and Qwen3-VL models. The [Qwen3-VL CPU test](../../tests/test_peagle_qwen3_vl.py) exercises
generation, capture, visual checks, two training steps and export/reload
with random weights.
See the [algorithm matrix](../../ALGORITHM_MATRIX.md) for validation scope.

## Recorded GPU smoke

### Qwen2.5-VL-3B-Instruct

Run `af0fb0c0e941/attempt-001/B` used **Qwen2.5-VL-3B-Instruct** with
one draft layer, eight anchors, BF16 and seed 17 on one RTX A6000
(PyTorch 2.13.0, Transformers 5.12.1). It reused features from 64 COCO
images. All 14 trainable tensors received gradients. The target and
drafter visual checks passed.

Mean training KL fell from 8.4550 over steps 1–10 to 5.0805 over
steps 119–128. Later predictions remained concentrated. On 256 fixed
training prefixes, the fourth position produced just two distinct top
choices. This small run documents training behavior on those examples.

On 16 separate images, sequential verification matched all 512 greedy
target tokens (32 per image). The verifier accepted 131 draft tokens in
381 rounds. Of those, 43 came from the first round of each prompt
combined. Fourteen captions shared the first four target tokens, so
the repeated opening influences this average. Sequential verification
still required 512 target calls. Reloading the native export reproduced
all 14 checkpoint tensors exactly.

### Qwen3-VL-8B-Instruct

Run `1f6c908e8e94/attempt-001/B` used the dense 8B teacher on one RTX A6000
(BF16, PyTorch 2.13.0, Transformers 5.12.1). The one-layer draft used
eight anchors and seed 17. The teacher regenerated answers for 64 COCO
images and supplied fresh features. Both visual checks passed, all 14
trainable tensors received gradients and all 14 exported tensors matched
the checkpoint on reload. Mean training KL fell from 13.9242 (steps 1–10)
to 5.2174 (steps 119–128).

**Quality finding.** The run finished with `completed_with_findings`.
We compared the initial and final checkpoints on the same 256 training
prefixes (four evenly spaced per image with four supervised tokens each).
Mean forward KL fell from 11.9432 to 4.8875, but the last three positions
each chose token ID 264 on every sampled prefix.

| Draft position | Distinct teacher choices | Distinct trained choices | Trained top-1 matches on training prefixes | Accepted / checked on development images |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 117 | 62 | 124/256 | 111/367 |
| 2 | 129 | 1 | 14/256 | 21/108 |
| 3 | 118 | 1 | 74/256 | 0/21 |
| 4 | 140 | 1 | 17/256 | Never reached |

On 16 development images disjoint from training, sequential verification
matched all 512 greedy tokens and made 512 target forward calls. It accepted
132 tokens in 380 rounds, including 13 rounds with no proposals at the
output limit.

For position `j` (one-based), count a check only when the round offers
at least `j` tokens and the first `j - 1` proposals matched. A rejection
ends the check for that round. This denominator differs from
`per_slot_acceptance`, which includes every round offering that position.

The 16 captions share their first two tokens. Excluding each image's first
round leaves 95 accepted tokens at position 1 and eight at position 2.
All eight were ID 264. The trace records accepted lengths, so it cannot
identify rejected proposals.

We reused these images for tuning and a separate single-request latency
check (`b250d2eed040/bench-eommexwa`). The 512-step control trained from
the same initialization. Its net gain in accepted tokens came from position 1.
The reference verifier still runs the target once per output token.
Both drafts were slower than native greedy generation on this workload.
