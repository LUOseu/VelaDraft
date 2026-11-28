# 复现固定前缀的原生 decode 与 verify 注意力对照

使用 SGLang 0.5.23、RTX 4090、Qwen3-VL-8B-Instruct 和原有 DFlash。媒体、问题、并发 2、64 token 输出预算及确定性 Triton 配置来自上一轮实验。脚本从已归档的 AR 与两行验证输出找到共同历史的最后一个 token，并在隔离的代码目录注册诊断探针。 [模型与确定性执行配置](../vela_v2_sglang_video_deterministic_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-models
export VELA_VIDEO_ASSETS=/path/to/official-annotations-and-video-panel
export VELA_SGLANG_ENV=/path/to/sglang-0.5.23-environment
export VELA_SGLANG_VIDEO_DEPS=/path/to/native-video-dependencies
export CUDA_HOME=/path/to/cuda-toolkit
export WORK=/path/to/fresh-experiment-directory
campaign="$PWD/research/vela_v2_sglang_verify_decode_probe_4090"
prior="$PWD/research/vela_v2_sglang_video_deterministic_4090"
mkdir -p "$WORK/code" "$WORK/raw"
git archive 68e0a6022e0abeef0b57e6f6ef6ee959c6b651ae vlm_dflash scripts pyproject.toml \
  research/vela_v2_sglang_video_budget_4090/video_qa.py | tar -xf - -C "$WORK/code"
git archive 7974a251c0d25ae1f020f3b996a78bfa2a678fce \
  research/vela_v2_sglang_verify_decode_probe_4090 | tar -xf - -C "$WORK/code"
for file in profiles deterministic; do
  gzip -dc "$prior/raw/$file.json.gz" >"$WORK/raw/$file.json"
done
gzip -dc "$prior/raw/det-ar.json.gz" >"$WORK/raw/reference-ar.json"
gzip -dc "$prior/raw/det-narrow-borrowed.json.gz" >"$WORK/raw/reference-verify.json"
bash "$WORK/code/research/vela_v2_sglang_verify_decode_probe_4090/run.sh" "$WORK"
```

三个独立原生进程依次执行 AR 记录、仅观察的验证 kernel 重放、单查询替换。验证侧用实际有序 KV 索引重建该查询可见的因果前缀，重新调用固定配置的原生 decode。重放时关闭 KV 写回。运行时记录每层 Q、K、V 和注意力输出哈希，以及两种输出的逐元素差异。替换臂只在指定输入位置替换该查询的各层注意力结果。哈希与额外 forward 以诊断为目的。

```bash
(cd "$WORK/code" && gzip -dc "$campaign/raw/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-verify-decode-probe-summary.json
cmp summary.json /tmp/vela-verify-decode-probe-summary.json
```
