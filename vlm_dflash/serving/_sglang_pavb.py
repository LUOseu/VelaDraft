"""Checkpoint contract shared by the SGLang converter and borrowed worker."""

from ..dflash.post_attention_value_bridge import PAVB_SCORE_EXTENSIONS

PAVB_ARCH = "VelaPavbDFlashDraftModel"


def validate_pavb_config(settings, visual_layer_ids):
    if (
        not isinstance(settings, dict)
        or settings.get("mode") not in ("per_head", "cross_head")
        or type(settings.get("separate_query")) is not bool
    ):
        raise ValueError("SGLang PAVB requires a bridge mode and a Boolean separate_query.")
    if any(type(settings.get(name, False)) is not bool for name in PAVB_SCORE_EXTENSIONS):
        raise ValueError("SGLang PAVB score extension flags must be Boolean.")
    trained_layers = settings.get("target_layer_ids")
    if (
        not isinstance(trained_layers, list)
        or not trained_layers
        or any(type(layer) is not int or layer < 0 for layer in trained_layers)
        or trained_layers != list(visual_layer_ids)
    ):
        raise ValueError("SGLang PAVB requires the checkpoint's trained visual layer mapping.")
