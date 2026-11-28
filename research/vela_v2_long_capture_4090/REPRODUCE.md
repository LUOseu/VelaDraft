# 复现长视频按需捕获

输入使用 Video-MME `625` 的同一个 34 分 44.4 秒原片，模型沿用本仓库已验证的 Qwen3-VL-8B 和 DFlash 第 75,000 步权重。复用 128 帧记录里的答复文件，三种视频长度都使用相同的 48 个答复 token。4090 主机使用 PyTorch 2.8.0+cu128、Transformers 5.12.1 与 FFmpeg 7.0.2，并保持目标 BF16 和 SDPA。按需捕获的层索引对齐 HF 的 decoder 输出，最后一层按 HF 的规则使用归一化之后的输出。 [原片和模型准备](../vela_v2_video_4090/REPRODUCE.md) · [HF 原生输出采集](https://github.com/huggingface/transformers/blob/v5.12.1/src/transformers/utils/output_capturing.py)

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
QUESTION="Describe the most important visible events in chronological order in complete sentences."
for count in 256 512 1024; do
  python scripts/sample_video_frames.py --video "$VIDEO" --sample-id Video-MME/625 \
    --count "$count" --height 384 --width 704 \
    --frames-out "$INPUTS/frames-$count.npy" --metadata-out "$INPUTS/media-$count.json"
done

capture() {
  label=$1
  count=$2
  shift 2
  python scripts/capture_video_features.py --config "$CONFIG" --contract "$CONTRACT" \
    --frames "$INPUTS/frames-$count.npy" --media-metadata "$INPUTS/media-$count.json" \
    --frame-count "$count" --question "$QUESTION" --reference "$REF16K" \
    --out "$RESULTS/$label" "$@"
}

capture capture32-all-a 256 --hidden-capture all --summary-only
capture capture32-selected-a 256 --hidden-capture selected --summary-only
capture capture32-selected-b 256 --hidden-capture selected --summary-only
capture capture32-all-b 256 --hidden-capture all --summary-only
capture capture32-selected-rope 256 --hidden-capture selected --vision-rope-chunk-rows 32768 --summary-only

capture capture64-selected 512 --hidden-capture selected --target-head "$HEAD"
torchrun --standalone --local-addr 127.0.0.1 --nproc-per-node=1 scripts/train_visual_sharded.py \
  --backend nccl --features "$RESULTS/capture64-selected/features" --contract "$CONTRACT" \
  --checkpoint "$DRAFT" --steps 4 --anchors 16 --visual-chunk-rows 1024 --profile-phases \
  --no-save-weights --out "$RESULTS/train64"
```

每次调用独立加载模型，只在特征捕获前后同步并读取 CUDA allocator 峰值。32K 配对窗口正序一次、反序一次。 `--summary-only` 在 CPU 上对真实特征内容和 MRoPE 位置作哈希，并写入轻量 JSON。64K 使用常规 FeatureStore 持久化、mmap 读取并执行真实更新。32K 执行路径的记录是代码修订后的配对复测；64K 原始训练和修订后的复测用全部特征字节与位置哈希核对。

128K 使用同一原片的 1,024 个实际帧。行分块调用相同视觉 Q/K RoPE 公式，并保留前后两端的原生 dtype。匹配的 allocator 对照分别在默认设置和打开 expandable segments 的独立进程运行。使用脚本所记录的退出状态和异常位置解释单卡上限。 [原始运行命令](raw/run-capture-final.sh.gz) · [allocator 对照命令](raw/run-capture-expandable.sh.gz)

```bash
capture capture128-default 1024 --hidden-capture selected --summary-only
capture capture128-chunked 1024 --hidden-capture selected --vision-rope-chunk-rows 32768 --summary-only
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  capture capture128-expandable-chunked 1024 --hidden-capture selected --vision-rope-chunk-rows 32768 --summary-only
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  capture capture128-expandable-native 1024 --hidden-capture selected --summary-only
```

使用已完成的 128K 格式捕获产生正式 FeatureStore，再执行同权重训练。准备约 3.46 GB 的特征空间和同一目标的冻结头。实际试验复用指向已校验冻结头的 Linux 链接。跨节点传输该 FeatureStore 时随 shard 一同传输链接指向的权重文件。 [128K 原始执行命令](raw/run-train128.sh.gz)

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
capture capture128-stored 1024 --hidden-capture selected \
  --vision-rope-chunk-rows 32768 --target-head "$HEAD"
torchrun --standalone --local-addr 127.0.0.1 --nproc-per-node=1 scripts/train_visual_sharded.py \
  --backend nccl --features "$RESULTS/capture128-stored/features" --contract "$CONTRACT" \
  --checkpoint "$DRAFT" --steps 4 --anchors 16 --visual-chunk-rows 1024 --profile-phases \
  --no-save-weights --out "$RESULTS/train128"
```

复算原始读数时使用已归档的媒体和输入哈希。

```bash
cd research/vela_v2_long_capture_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-long-capture-summary.json
cmp summary.json /tmp/vela-long-capture-summary.json
```
