"""Experimental offline P-EAGLE for single-image Qwen2.5-VL and dense Qwen3-VL."""

from __future__ import annotations

from .base import AlgorithmMetadata, DrafterAlgorithm, EvidenceRecord, TrainingSignals
from .registry import register


def _options(cfg):
    algorithm = cfg.get("algorithm")
    options = algorithm.get("peagle", {}) if isinstance(algorithm, dict) else {}
    if not isinstance(options, dict) or set(options) - {"num_attention_heads", "context_layer_ids"}:
        raise ValueError("algorithm.peagle supports only num_attention_heads and context_layer_ids.")
    layers = options.get("context_layer_ids")
    if (not isinstance(layers, list) or len(layers) != 3
            or not all(type(i) is int and i >= 0 for i in layers) or len(set(layers)) != 3):
        raise ValueError("Set algorithm.peagle.context_layer_ids to three distinct target block IDs.")
    heads = options.get("num_attention_heads", 16)
    if type(heads) is not int or heads < 1:
        raise ValueError("algorithm.peagle.num_attention_heads must be a positive integer.")
    return {"context_layer_ids": list(layers), "num_attention_heads": heads}


class PEagleAlgorithm(DrafterAlgorithm):
    name = "peagle"
    metadata = AlgorithmMetadata(
        name="peagle",
        description="P-EAGLE parallel proposals from three target layers, with sequential greedy verification.",
        maturity=dict(architecture="experimental", training="experimental", multimodal="experimental",
                      runtime="experimental"),
        references={
            "paper": "https://arxiv.org/abs/2602.01469",
            "upstream": "https://github.com/vllm-project/speculators",
            "commit": "db305f14c362c7edb89f99782f1943a8936f61ec",
            "port_notes": "docs/upstream/peagle.md",
            "algorithm_doc": "docs/algorithms/peagle.md",
        },
        capabilities=dict(image=True, multi_image=False, multi_turn=False, video=False, eval=True, export=True,
                          online=False, npu=False, parallel_verification=False),
        targets={"qwen25_vl": "gpu_smoke", "qwen3_vl": "gpu_smoke"},
        evidence=(
            EvidenceRecord(
                "qwen25_vl", "single_image", "offline", "gpu_smoke",
                "af0fb0c0e941/attempt-001/B (RTX A6000, Qwen2.5-VL-3B, 128 updates, "
                "16/16 sequential greedy exact, native export and reload). "
                "See configs/smoke_peagle.yaml and docs/algorithms/peagle.md.",
            ),
            EvidenceRecord(
                "qwen3_vl", "single_image", "offline", "gpu_smoke",
                "1f6c908e8e94/attempt-001/B (RTX A6000, Qwen3-VL-8B, 128 updates, 16/16 sequential "
                "greedy exact, native export and reload). completed_with_findings: positions 2–4 "
                "always predicted ID 264 on 256 sampled training prefixes. See docs/algorithms/peagle.md.",
            ),
        ),
        training_signals=TrainingSignals(
            hard_label="None. The assistant mask selects eligible continuations.",
            context_layers="Three ordered target block outputs paired with one-token-shifted embeddings.",
            teacher_final_hidden="Required. Project post-normalization states with the frozen target head.",
            distribution_objective="Mean forward KL from teacher to draft over valid continuation positions.",
            confidence_objective="None.",
            stage="Single stage, offline.",
            block_convention="A known anchor plus block_size - 1 future tokens. Later inputs use shared learned masks.",
        ),
    )

    def validate_config(self, cfg):
        from ..objectives import resolve_recipe

        resolve_recipe(cfg, self.name)
        opts = _options(cfg)
        draft = cfg.get("drafter") or {}
        train = cfg.get("train") or {}
        if str(train.get("feature_mode", "offline")).lower() != "offline":
            raise ValueError("P-EAGLE supports offline captures only.")
        self.validate_devices(cfg, training=True)
        if (cfg.get("capture") or {}).get("store_final_hidden") is not True:
            raise ValueError("P-EAGLE requires capture.store_final_hidden=true for teacher distributions.")
        for key, minimum in (("num_hidden_layers", 1), ("block_size", 2), ("num_anchors", 1)):
            if type(draft.get(key)) is not int or draft[key] < minimum:
                raise ValueError(f"drafter.{key} must be an integer >= {minimum}.")
        if draft["num_hidden_layers"] > 2:
            raise ValueError("P-EAGLE supports one or two draft layers.")
        if not set(opts["context_layer_ids"]).issubset(draft.get("capture_layer_ids") or []):
            raise ValueError("drafter.capture_layer_ids must include all three P-EAGLE context layers.")
        if draft.get("attention_backend") != "sdpa" or draft.get("spatial_rope_enabled") is not False:
            raise ValueError("P-EAGLE uses attention_backend=sdpa and spatial_rope_enabled=false.")
        if draft.get("sample_from_anchor") or draft.get("loss_decay_gamma") is not None:
            raise ValueError("P-EAGLE uses uniform KL after the anchor. Set loss_decay_gamma=null.")
        if draft.get("visual_top_k") or draft.get("ce_chunk_size") or train.get("compile_draft_layers"):
            raise ValueError("P-EAGLE does not support visual routing, chunked CE or compiled draft layers.")

        for key in ("attention_memory_budget_gb", "visual_loss_lambda", "teacher_projection_dedup",
                    "recipe_compile_tv_kl", "recipe_precompute_grad", "recipe_row_compaction",
                    "intermediate_size"):
            if draft.get(key):
                raise ValueError(f"P-EAGLE does not support drafter.{key}.")
        if draft.get("anchor_layout", "padded") != "padded":
            raise ValueError("P-EAGLE requires drafter.anchor_layout=padded.")

    def validate_target(self, contract):
        head = contract.get("head") or {}
        if contract["target"]["model_type"] not in ("qwen2_5_vl", "qwen3_vl"):
            raise ValueError("P-EAGLE requires Qwen2.5-VL or dense Qwen3-VL.")
        if head.get("final_logit_softcapping"):
            raise ValueError("P-EAGLE requires an unmodified linear teacher head.")

    def validate_feature_manifest(self, manifest, *, index=()):
        if manifest.get("stores_final_hidden") is not True:
            raise ValueError("P-EAGLE features lack teacher states. Recapture with capture.store_final_hidden=true.")
        # A last-turn-only capture can have just one regenerated answer even
        # with earlier turns. Only the capture manifest records that distinction.
        version, multi = manifest.get("schema_version"), manifest.get("num_multi_turn")
        if type(version) is not int or version != 1 or type(multi) is not int or multi != 0:
            raise ValueError(
                "P-EAGLE requires single-image, single-turn features with schema_version=1 and "
                "num_multi_turn=0. Recapture features if either field is missing."
            )
        for row in index:
            span = row.get("image_span")
            if (not isinstance(span, list) or len(span) != 2
                    or row.get("image_spans", [span]) != [span] or row.get("n_images", 1) != 1
                    or row.get("n_turns", 1) != 1 or row.get("n_conversation_turns", 2) != 2):
                raise ValueError(
                    "P-EAGLE requires single-image, single-turn features. "
                    f"Check index.jsonl for sample {row.get('sample_id')!r}."
                )

    def plan_knobs(self, cfg, contract=None):
        return _options(cfg)

    def build_draft_config(self, contract, cfg):
        from transformers import LlamaConfig

        self.validate_config(cfg)
        self.validate_target(contract)
        draft, text, opts = cfg["drafter"], contract["text"], _options(cfg)
        width, heads = int(text["hidden_size"]), opts["num_attention_heads"]
        if width % (2 * heads):
            raise ValueError("P-EAGLE head dimension must be even and evenly divide the target width.")
        if not set(opts["context_layer_ids"]).issubset(contract["layers"]["capture_layer_ids"]):
            raise ValueError("P-EAGLE context layers are missing from the target contract.")
        return LlamaConfig(
            architectures=["PEagleDraftModel"], vocab_size=text["vocab_size"], hidden_size=width,
            intermediate_size=4 * width, num_hidden_layers=draft["num_hidden_layers"],
            num_attention_heads=heads, num_key_value_heads=heads, rms_norm_eps=1e-6,
            target_layer_ids=opts["context_layer_ids"], block_size=draft["block_size"],
            mask_token_id=draft["mask_token_id"], attn_implementation="sdpa",
        )

    def build_trainer_module(self, draft_config, contract, cfg, embed_weight, lm_head_weight=None):
        from ..dflash.factory import build_trainer_module
        from ..peagle.model import PEagleDraftModel
        from ..peagle.trainer import PEagleTrainerModule

        if tuple(embed_weight.shape) != (draft_config.vocab_size, draft_config.hidden_size):
            raise ValueError("P-EAGLE embedding shape disagrees with target vocabulary or width.")
        tied = contract.get("head", {}).get("tie_word_embeddings")
        if tied is not None and bool(tied) != (lm_head_weight is None):
            raise ValueError("P-EAGLE teacher head does not match the target's tie_word_embeddings.")

        def trainer(draft_model, target_embed_tokens, target_lm_head, num_anchors, **kwargs):
            return PEagleTrainerModule(draft_model, target_embed_tokens, target_lm_head, num_anchors=num_anchors)

        return build_trainer_module(draft_config, contract, cfg, embed_weight, lm_head_weight,
                                    model_class=PEagleDraftModel, module_class=trainer)

    def checkpoint_metadata(self, contract, cfg, draft_config):
        return {
            "draft_config": draft_config.to_dict(), "attention_backend": "sdpa",
            "objective_profile": "forward_kl",
            "mask_token_id": draft_config.mask_token_id, "block_size": draft_config.block_size,
            "num_anchors": cfg["drafter"]["num_anchors"], "loss_decay_gamma": None,
            "target_layer_ids": list(draft_config.target_layer_ids), "peagle": _options(cfg),
        }

    def build_inference_module(self, draft_config_dict, attention_backend):
        from transformers import LlamaConfig
        from ..peagle.model import PEagleDraftModel

        if draft_config_dict.get("model_type") != "llama" or attention_backend != "sdpa":
            raise ValueError("Expected a P-EAGLE Llama draft with SDPA.")
        return PEagleDraftModel(LlamaConfig.from_dict(draft_config_dict))

    def load_decoder(self, checkpoint_path, map_location="cpu"):
        import torch

        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        if checkpoint.get("format") != "vlm-dflash-ckpt-v1" or checkpoint.get("algorithm") != self.name:
            raise ValueError("Expected a VelaDraft P-EAGLE checkpoint.")
        draft = self.build_inference_module(checkpoint["draft_config"], checkpoint["attention_backend"])
        draft.load_state_dict(checkpoint["model"])
        return draft.eval(), checkpoint


register(PEagleAlgorithm())
