# Reproducing the external Oracle and OCRBench pilots

Prepare both panels from the pinned annotation and image sources. The preparer reads bounded ranges of the upstream archives. The metadata records each selected source row and image digest. [ALLaVA metadata](raw/allava-meta.json.gz) · [OCRBench metadata](raw/ocrbench-meta.json.gz)

```bash
python scripts/prepare_slot_oracle_panels.py --output-dir "$PANELS"
```

Use the same Qwen3-VL-8B model and `CONFIG` as the original single-card pilot. `STAGE1` is its 64-update off-policy TV checkpoint and `STAGE2` resumes it with 64 on-policy updates. `DFLASH2` is the published checkpoint identified by the archived repository revision and SHA. [DFlash stage recipe](../vela_v2_validation_4090/REPRODUCE.md) · [DFlash2 source](raw/dflash2-source.json.gz)

```bash
for panel in allava ocrbench; do
  src="$PANELS/$panel"
  python scripts/diagnose_slot_oracle.py --config "$CONFIG" \
    --panel-jsonl "$src/panel.jsonl" --meta "$src/meta.json" --panel "$panel-v2-pilot" \
    --checkpoint stage1="$STAGE1" --checkpoint stage2="$STAGE2" \
    --device cuda:0 --limit 16 --new-tokens 32 --anchors 4 --top-k 16 \
    --output "$RUNS/$panel-dflash-oracle.json"
  python scripts/diagnose_slot_oracle.py --config "$CONFIG" --set algorithm.name=dflash2 \
    --panel-jsonl "$src/panel.jsonl" --meta "$src/meta.json" --panel "$panel-v2-pilot" \
    --checkpoint published="$DFLASH2" --device cuda:0 --limit 16 --new-tokens 32 --anchors 4 \
    --output "$RUNS/$panel-dflash2-oracle.json"
done

src="$PANELS/ocrbench"
python scripts/benchmark_sampling.py --config "$CONFIG" --panel-jsonl "$src/panel.jsonl" --meta "$src/meta.json" \
  --references "$src/references.jsonl" --reference-metric ocrbench-v1 --checkpoint "$STAGE2" \
  --output "$RUNS/ocrbench-dflash-sampling.json" --device cuda:0 --limit 16 --new-tokens 64 --seeds 11 29 43
```

```bash
cd research/vela_v2_external_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-v2-external-summary.json
cmp summary.json /tmp/vela-v2-external-summary.json
```
