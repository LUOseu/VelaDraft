"""Checkpoint contract shared by the SGLang converter and borrowed worker."""

PAVB_ARCH = "VelaPavbDFlashDraftModel"


def validate_pavb_config(settings, visual_layer_ids):
    if (
        not isinstance(settings, dict)
        or settings.get("mode") not in ("per_head", "cross_head")
        or type(settings.get("separate_query")) is not bool
    ):
        raise ValueError("SGLang PAVB requires a bridge mode and a Boolean separate_query.")
    trained_layers = settings.get("target_layer_ids")
    if (
        not isinstance(trained_layers, list)
        or not trained_layers
        or any(type(layer) is not int or layer < 0 for layer in trained_layers)
        or trained_layers != list(visual_layer_ids)
    ):
        raise ValueError("SGLang PAVB requires the checkpoint's trained visual layer mapping.")
