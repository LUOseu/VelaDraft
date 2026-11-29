# 复现借用视觉 KV 的层映射校准

使用发布版 Qwen3-VL-8B DFlash 和短图 ChartQA/COCO 面板。校准使用 24 条再生训练回答。前 12 张用于搜索，后 12 张用于复选，每张取三个有完整七槽视野的参考锚点。训练两组和 16 张留出图按图像字节去重。两组训练样本不更新模型参数。 [准备数据和模型](../vela_v2_4090/REPRODUCE.md)

```bash
export VELA_ASSET_ROOT=/path/to/assets-and-training-environment
export RESULTS=/path/to/fresh-experiment-directory
campaign=research/vela_v2_visual_layer_mapping_4090
mkdir -p "$RESULTS/code"
git archive 1be3c0a766b8eebd57ff3ac960de9cda02c7d07e vlm_dflash scripts pyproject.toml "$campaign/run.sh" \
  | tar -xf - -C "$RESULTS/code"
bash "$RESULTS/code/$campaign/run.sh" "$RESULTS"
```

搜索逐一替换默认映射的一个目标层，并维持层的深度顺序。按七槽前缀累计匹配量排序，再比较第三槽。复选包含默认映射与搜索前四名替代，两个指标都打平时优先默认。留出评估独立比较默认、复选排名最高的替代映射和同预算投影，使用相同的前 128 个视觉位置与每图 32 token 的贪婪续写。即使复选保留默认，替代仍进入留出评估以审计校准选择。

```bash
archive="$PWD/$campaign/raw"
(cd "$RESULTS/code" && gzip -dc "$archive/source-sha256.txt.gz" | shasum -a 256 -c)
cd "$campaign"
shasum -a 256 -c SHA256SUMS
python3 summarize.py >/tmp/vela-visual-layer-mapping-summary.json
cmp summary.json /tmp/vela-visual-layer-mapping-summary.json
```
