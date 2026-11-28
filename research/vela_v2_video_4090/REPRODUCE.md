# 复现 4090 原生视频捕获和视觉分片

模型沿用 Qwen3-VL-8B-Instruct 与 DFlash 第 75,000 步发布权重。输入先固定为同一视频的 256 个原始帧，再分别读取 128 和 256 帧。帧保留 FFmpeg 实读的 presentation timestamp，并按等长视觉 patch 对齐后交给 Qwen 的原生视频 processor。后续两组都使用真实的视频 token、时间戳分隔与三轴 MRoPE。 [模型和特征准备](../vela_v2_4090/REPRODUCE.md) · [Qwen3-VL 原生视频接口](https://huggingface.co/docs/transformers/v5.7.0/en/model_doc/qwen3_vl)

抽帧在安装 FFmpeg 和 ffprobe 的 CPU 机器上完成。横屏输入使用 384×704，竖屏输入使用 704×384，两种布局对应的理论视觉长度相同。读取捕获结果里的 native grid 和 token 计数可确认真实工作量。SA-V 实拍例子使用 SAM 2 快照中 `sav_dataset/example/sav_000001.mp4`。Video-MME 使用官方仓库修订版 `ead1408f75b618502df9a1d8e0950166bf0a2a0b` 的 `videos_chunked_09.zip` 内 `data/iCQmfRMwHfA.mp4`。SHA、ZIP 成员边界和帧时间戳在各自的媒体记录中。 [Video-MME 数据清单](https://github.com/MME-Benchmarks/Video-MME) · [SA-V 来源](https://github.com/facebookresearch/sam2) · [官方视频元数据](raw/625-media.json.gz)

```bash
python scripts/sample_video_frames.py --video "$VIDEO" --sample-id "$ID" \
  --count 256 --height "$HEIGHT" --width "$WIDTH" \
  --frames-out "$INPUTS/frames.npy" --metadata-out "$INPUTS/media.json"
```

探测和解码可在两台机器执行。Video-MME 的试验先在本地用 ffprobe 读取原片的流、帧总数和时长，再把 58 MB 原片传到 CUDA 主机。在 CUDA 主机用 `--source-info "$PROBE"` 与 `--reuse-probe` 复用包含源视频 SHA‑256 的探测结果，并由 FFmpeg 7.0.2 读取实际帧时间戳。归档的 Video-MME 媒体记录包含全部可复用字段。 [FFmpeg 发布二进制来源](https://pypi.org/project/imageio-ffmpeg/0.6.0/)

复算原始 FeatureStore 的摘要时，先核对解码数组的 SHA‑256，再使用对应归档中的媒体 JSON 作为捕获输入。该文件保留本次采样及计时等来源字段。 [SA-V 媒体记录](raw/sav-media.json.gz) · [Video-MME 媒体记录](raw/625-media.json.gz)

`$CONFIG` 与 `$CONTRACT` 来自同一个发布目标。可传入相同目标上已经捕获的 `target_head.pt` 减少重复写入。捕获保存一个正式格式的离线 FeatureStore。32K 组复用 16K 组的答复 token，保持监督长度、答案与模型相同。记录的 GPU 时间按阶段同步，含 CPU 专属的视频输入转换字段。 `--profile-phases` 记录输入准备、实际 AdamW 更新和 CUDA allocator 峰值。

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
QUESTION="Describe the most important visible events in chronological order in complete sentences."

capture() {
  label=$1
  count=$2
  shift 2
  python scripts/capture_video_features.py --config "$CONFIG" --contract "$CONTRACT" \
    --frames "$INPUTS/frames.npy" --media-metadata "$INPUTS/media.json" --frame-count "$count" \
    --question "$QUESTION" --new-tokens 48 --target-head "$HEAD" \
    --hidden-capture all --out "$RESULTS/$label" "$@"
}

train() {
  label=$1
  chunk=$2
  torchrun --standalone --local-addr 127.0.0.1 --nproc-per-node=1 scripts/train_visual_sharded.py \
    --backend nccl --features "$RESULTS/$label/features" --contract "$CONTRACT" --checkpoint "$DRAFT" \
    --steps 4 --anchors 16 --visual-chunk-rows "$chunk" --profile-phases --no-save-weights \
    --out "$RESULTS/train-$label-chunk$chunk"
}

capture 16k 128
train 16k 256
capture 32k 256 --reference "$RESULTS/16k/capture_summary.json"
train 32k 256
train 32k 1024

python scripts/benchmark_shared_visual_video.py --config "$CONFIG" --contract "$CONTRACT" --checkpoint "$DRAFT" \
  --frames "$INPUTS/frames.npy" --media-metadata "$INPUTS/media.json" --frame-count 128 \
  --question "$QUESTION" --new-tokens 16 --warmup 1 --repeats 2 --output "$RESULTS/serving-16k.json"
```

训练每臂使用独立的启动进程，第一步用于预热，后续三步计入稳态中位数。服务对照每臂先预热一次，再正序和反序各测一次。固定 stride-32 与动态 Top‑K 复用同一目标 K/V 表示、草稿权重、目标层和视觉行预算。全量投影提供发布权重的独立对照。三个草稿臂逐 token 核对同一原生 HF 贪婪输出。

核对命令、原始窗口和复算结果。

```bash
cd research/vela_v2_video_4090
shasum -a 256 -c SHA256SUMS
python summarize.py raw --clips sav 625 --output /tmp/vela-native-video-summary.json
cmp summary.json /tmp/vela-native-video-summary.json
```
