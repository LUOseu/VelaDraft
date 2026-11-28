# DFlash (reference algorithm, frozen)

Status: **stable / validated** on Qwen2.5-VL-3B and Qwen3-VL-8B (single image).

DFlash is this repo's reference block-parallel drafter: every anchor slot is
denoised with a mask token in one block forward, supervised by a decayed block
cross-entropy over slots `1..block_size-1` (slot 0 is the clean anchor and is
not supervised). The implementation is a port of the read-only reference
`jacky566/Automodel_lao` @ `d21fb5aa` (Apache-2.0, NeMo-AutoModel DFlash
modules); the port map and the exact training semantics are documented in
`docs/REFERENCE.md` and that file is the source of truth.

Freeze policy (v0.2):

- The training objective, block layout, acceptance-length definition and
  checkpoint field names stay unchanged; results remain comparable to every
  run recorded in `BENCHMARKS.md`.
- Config knobs (`drafter.*`) may be added, but existing keys keep their
  semantics.
- The algorithm is exposed through the registry as `dflash`
  (`vlm_dflash/algorithms/dflash.py`); the implementation modules stay in
  `vlm_dflash/dflash/`.

## What a checkpoint records

Written by `train` (see `vlm_dflash/dflash/train.py`), verified by `eval`:

- `algorithm: "dflash"` — algorithm identity (eval/export hard-fail on mismatch);
- `draft_config`, `attention_backend`, `mask_token_id`, `block_size`,
  `num_anchors`, `loss_decay_gamma`, `target_layer_ids`;
- `head` (`tied_embedding` / `target_lm_head`) — must match the target's
  runtime head tie state;
- `identity` — the target/processor fingerprint chain.

## Load the published MMFlash 4B drafter

To inspect the drafter or run a single PyTorch draft block, download the
[published MMFlash checkpoint](https://huggingface.co/FSCCS/Qwen3.5-4B-MMFlash):

```bash
hf download FSCCS/Qwen3.5-4B-MMFlash config.json model.safetensors \
  --revision 9998e9e6b796048adf7ace9c614f474ed3f69dbb --local-dir mmflash-4b
```

```python
from vlm_dflash.export.hf import load_mmflash_drafter

draft = load_mmflash_drafter("mmflash-4b")
print(draft.block_size, draft.target_layer_ids)  # 16, [1, 8, 15, 22, 29]
```

The loader reads the single safetensors file on CPU and preserves its BF16
parameters. For a draft block, concatenate the paired Qwen3.5-4B target's
post-layer features in the printed order (HF `hidden_states[i + 1]` for each
layer `i`). Supply the target's embeddings for one anchor and 15 mask tokens.
The drafter uses its own 1-D positions. Apply the target's output head to the
last 15 output positions to obtain proposal logits. This API covers only the
draft forward pass. Full speculative decoding also requires target verification.

The integration test checks the weight file's SHA-256 against the pinned
release, then runs one CPU block with synthetic inputs:

```bash
VLM_DFLASH_TEST_MMFLASH=mmflash-4b python -m pytest tests/test_mmflash_loader.py -k published_mmflash_4b
```

## Evidence

Measured acceptance (sequential verification, greedy, token-exact):

- Qwen2.5-VL-3B, 512-sample corpus (rerun 2026-10-11): AL 1.198, 64/64 exact;
- Qwen2.5-VL-3B, 2K: AL 1.630, 128/128 exact, per-slot
  `[.413, .149, .048, .015, .004, .001, 0]`;
- Qwen3-VL-8B, 512-sample corpus: AL 1.322.

See `BENCHMARKS.md` for the table and `docs/REFERENCE.md` for the runtime
verification-mode details.
