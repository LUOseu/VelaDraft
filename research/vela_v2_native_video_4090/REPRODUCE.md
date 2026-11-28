# 复现 SGLang 原生视频和 Video-MME 子集

单张 RTX 4090 上运行 SGLang 0.5.23、Qwen3-VL-8B-Instruct 和第 75,000 步的 DFlash 发布权重。原生 AR、标准投影和目标视觉页借用使用同一目标、贪婪采样和视频输入。引擎开关、目标与草稿文件哈希、原生视频网格和每请求序列保存在原始报告里。 [SGLang 环境和草稿转换](../vela_v2_sglang_4090/REPRODUCE.md)

本次使用 SGLang 原生 Decord 分支，版本为 0.6.0。该分支读取原始 MP4。CUDA 主机的 TorchCodec 能导入 Python 包，但解码时缺少匹配的 FFmpeg 动态库。Decord 可安装到独立目录并用 `PYTHONPATH` 加入，保持现有环境供其他试验复用。 [Decord 0.6.0](https://pypi.org/project/decord/0.6.0/) · [解码分支实现](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/utils/video_decoder.py)

```bash
python -m pip install --target "$VIDEO_DEPS" --no-deps decord==0.6.0
export PYTHONPATH="$PWD:$VIDEO_DEPS"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_CUDA_ARCH_LIST=8.9 FLASHINFER_CUDA_ARCH_LIST=8.9
gzip -dc research/vela_v2_native_video_4090/raw/engine-options.json.gz > "$RESULTS/engine-options.json"
```

`$ANNOTATIONS` 指向官方 Video-MME v1 的 `videomme/test-00000-of-00001.parquet`。视频文件在 `$VIDEOS`，用编号或 YouTube ID 命名 MP4。长序列使用 `625` 的原片。问答扩展子集另加两段短片 `163`、`275` 和一段中等时长片 `355`，按已缓存的官方 ZIP 20 中的压缩成员大小选择。视频 SHA-256 和提取时校验的 ZIP CRC 均归档。评分使用官方无字幕问题格式与固定修订的答案提取。 [官方数据](https://huggingface.co/datasets/lmms-lab/Video-MME) · [官方答案提取实现](https://github.com/thanku-all/parse_answer/blob/afd52cfe3dde5b3685e0d7cf576f292c756860c758/eval_your_results.py) · [子集选择](raw/selection.json.gz)

图像阶段采用原有 `--source` 和 `--images-dir`。视频阶段使用 `--video-mme` 和 `--videos-dir`，可重复给出 `--video-id`。本次空间尺寸使用 448×672，同时对齐 SGLang v0.5.23 原生视频 loader 的 28 和 Qwen3‑VL 的 32。处理器使用实际原始帧里的时间信息。前端对每次请求保留真实 span，离线复算使用独立的 scheduler 视频 token 计数和时间组几何核对工作量。

```bash
trial() {
  label=$1
  arm=$2
  shift 2
  draft=()
  if [ "$arm" != ar ]; then
    draft=(--draft "$SGLANG_DRAFT")
  fi
  python scripts/benchmark_native_visual_sglang.py --arm "$arm" "${draft[@]}" \
    --target "$TARGET" --video-mme "$ANNOTATIONS" --videos-dir "$VIDEOS" --video-decoder decord \
    --video-height 448 --video-width 672 --max-num-seqs 2 --gpu-memory-utilization 0.65 \
    --warmup 1 --new-tokens 4 --timeout 240 --engine-options "$RESULTS/engine-options.json" \
    --output "$RESULTS/$label-$arm.json" "$@"
}

for frames in 128 256; do
  for arm in ar projected borrowed; do
    trial "long-$frames" "$arm" --video-id 625 --video-frames "$frames" --max-model-len 40960 \
      --requests 3 --concurrency 1 2
  done
done

for arm in ar projected borrowed; do
  trial panel-64 "$arm" --video-id 163 --video-id 275 --video-id 355 --video-id 625 \
    --video-frames 64 --max-model-len 16384 --requests 12 --concurrency 2
done
```

性能窗口来自本分支 `83dcd06` 的测量代码。之后的输入检查在同配置下重放原生 AR，检查真实视频占位符位置，并直接读取原生流的可见答复。收集的解码器选择与采样设置保持一致。重放结果单独归档。 [测量命令](raw/run-long.sh.gz) · [子集命令](raw/run-panel.sh.gz) · [严格重放](raw/run-input-audit.sh.gz)

视频描述试验使用同一原片，在并发 2 下各生成 32 token。视频大小和输入审计与 37,632 视频 token 的问答重放相同。每臂使用一个新进程，排除启动时间，全程保留原生输出 ID 和可见文本。直接传入 VelaServe 转换后的草稿目录和相同的引擎选项。 [描述运行命令](raw/run-description.sh.gz)

```bash
for arm in ar projected borrowed; do
  draft=()
  if [ "$arm" != ar ]; then
    draft=(--draft "$SGLANG_DRAFT")
  fi
  python research/vela_v2_native_video_4090/describe.py --arm "$arm" "${draft[@]}" \
    --target "$TARGET" --video "$VIDEOS/625.mp4" --engine-options "$RESULTS/engine-options.json" \
    --output "$RESULTS/description-$arm.json"
done
```

```bash
cd research/vela_v2_native_video_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --output /tmp/vela-native-video-summary.json
cmp summary.json /tmp/vela-native-video-summary.json
```
