# Reproducing the SGLang 0.5.23 pilot

The load campaign uses one 49,140 MiB RTX 4090, Qwen3-VL-8B-Instruct and the released DFlash step-75,000 weights. Convert the draft with target layer mapping `1,17,33` and use the matched 16-image validation slice. The archived target and draft SHA-256 records identify both weight sets. [Input preparation](../vela_v2_4090/REPRODUCE.md) · [SGLang conversion](../../docs/serving-bridge.md#sglang-0523-velaserve-worker)

Install SGLang 0.5.23 with Python 3.12 in a dedicated environment. The measured stack includes Torch 2.14.1+cu130, sglang-kernel 0.4.10 and FlashInfer 0.7.2. Restore the Python package pins, then register the repository's VelaServe entry point from the checked-out source. [SGLang release](https://github.com/sgl-project/sglang/releases/tag/v0.5.23) · [Frozen Python packages](raw/environment.freeze.txt.gz)

```bash
gzip -dc research/vela_v2_sglang_4090/raw/environment.freeze.txt.gz |
  sed '/^vlm-dflash @ /d' > /tmp/vela-sglang-0.5.23-requirements.txt
python -m pip install -r /tmp/vela-sglang-0.5.23-requirements.txt
python -m pip install --no-deps -e .
```

Expose a CUDA 13.0 compiler toolkit on `CUDA_HOME` to build the native sampling prewarm extension. The measured Python distribution used these component wheels in a dedicated prefix. FlashInfer's linker expects `lib64/libcudart.so` in that prefix. [NVCC version](raw/nvcc-version.log.gz) · [Successful sampler prewarm](raw/flashinfer-sampling-linked.log.gz)

```bash
python -m pip install --target "$CUDA_COMPONENTS" \
  nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88 \
  nvidia-cuda-cccl==13.0.85 nvidia-cuda-runtime==13.0.96 nvidia-curand==10.4.0.35
export CUDA_HOME="$CUDA_COMPONENTS/nvidia/cu13"
test -e "$CUDA_HOME/lib64" || ln -s lib "$CUDA_HOME/lib64"
test -e "$CUDA_HOME/lib64/libcudart.so" || ln -s libcudart.so.13 "$CUDA_HOME/lib64/libcudart.so"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9 FLASHINFER_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export SGLANG_IMAGE_MAX_PIXELS=1048576
```

The projected arm attaches only the Qwen3-VL hidden-state capture callback through `VELA_SGLANG_CAPTURE_ONLY=1`. The borrowed arm uses the bridge's visual layer mapping. The load runner enables the plugin only for its selected role. `$SOURCE` is the prepared validation JSONL and `$IMAGES` its image root. [Common engine options](raw/common-engine.json.gz)

```bash
gzip -dc research/vela_v2_sglang_4090/raw/common-engine.json.gz > "$RESULTS/engine.json"
for arm in borrowed projected ar; do
  draft=()
  if [ "$arm" != ar ]; then
    draft=(--draft "$SGLANG_DRAFT")
  fi
  python scripts/benchmark_native_visual_sglang.py --arm "$arm" "${draft[@]}" \
    --target "$TARGET" --source "$SOURCE" --images-dir "$IMAGES" --engine-options "$RESULTS/engine.json" \
    --output "$RESULTS/load-$arm-final-eager.json" --seed 42 --limit 16 --requests 64 \
    --concurrency 1 8 16 32 64 --poisson-rps 8 --burst-size 32 --burst-interval 1 \
    --max-model-len 2048 --max-num-seqs 64 --gpu-memory-utilization 0.65 --new-tokens 24 \
    --warmup 8 --min-pixels 65536 --max-pixels 1048576 --timeout 120
done
```

For the two-image generation probes, run the archived smoke driver with the same local inputs. Pass `--graph` for the graph smoke and `--new-tokens 1` to exercise prefill-only request release. Set `SGLANG_PLUGINS=velaserve` with `VELA_SGLANG_TARGET_LAYERS=1,17,33` for borrowed execution, or with `VELA_SGLANG_CAPTURE_ONLY=1` for projected execution. Both speculative arms also pass `--draft "$SGLANG_DRAFT"`. The unmodified projected failure can be reproduced with the draft and both role variables unset. [Smoke driver](smoke.py)

```bash
python research/vela_v2_sglang_4090/smoke.py \
  --target "$TARGET" --source "$SOURCE" --images "$IMAGES" --output "$RESULTS/smoke.json"

cd research/vela_v2_sglang_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-v2-sglang-eager-summary.json
cmp summary.json /tmp/vela-v2-sglang-eager-summary.json
```
