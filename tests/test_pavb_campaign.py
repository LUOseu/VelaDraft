from pathlib import Path
from types import SimpleNamespace

import pytest


def test_g0_campaign_preserves_the_warm_start_and_charges_distillation(tmp_path):
    from scripts.run_pavb_campaign import build_stages
    from scripts.run_pavb_gate import ARMS, gate_plan

    work = tmp_path / "work"
    checkpoint = tmp_path / "published.pt"
    panels = {panel: tmp_path / panel for panel in ("ocrbench", "chartqa", "allava")}
    panel_sizes = {"ocrbench": 112, "chartqa": 256, "allava": 112}
    stages = build_stages(
        work=work, config=tmp_path / "config.json", train=tmp_path / "train", checkpoint=checkpoint,
        panels=panels, layers=(24, 28, 33), steps=80, distill_steps=20, anchors=32, accumulation=8,
        seed=4, kl_weight=0.3, visual_budget=128, panel_sizes=panel_sizes, max_new_tokens=128,
        reference_cache=work / "cache",
    )
    assert stages["prepare-cache"]["artifact"] == str(work / "cache" / "manifest.json")
    for name in ("projected_topk", "query_only", "per_head", "cross_head", "calibrate"):
        stage = stages[name]
        assert stage["dependencies"] == ["prepare-cache"]
        args = stage["command"]
        assert args[args.index("--checkpoint") + 1] == str(checkpoint)
        assert args[args.index("--visual-selection") + 1] == "topk_attn"
    assert "--pavb-distill" in stages["calibrate"]["command"]
    assert "--reference-kl-weight" not in stages["calibrate"]["command"]
    calibrated = stages["distilled_cross_head"]
    assert calibrated["dependencies"] == ["calibrate"]
    assert calibrated["previous_update_budget_stage"] == "calibrate"
    assert calibrated["command"][calibrated["command"].index("--checkpoint") + 1] == str(
        work / "calibrate" / "train" / "ckpt_final.pt"
    )
    for arm in ("projected_topk", "query_only", "per_head", "cross_head", "distilled_cross_head"):
        for panel in panels:
            evaluation = stages[f"eval-{arm}-{panel}"]
            assert evaluation["dependencies"] == [arm]
            assert Path(evaluation["artifact"]).parent == work / "eval"
            assert evaluation["command"][evaluation["command"].index("--limit") + 1] == str(panel_sizes[panel])

    gate = gate_plan({"stages": stages}, work)["stages"]
    assert ARMS == ("projected_topk", "query_only", "calibrate", "distilled_cross_head")
    assert "per_head" not in gate and "eval-calibrate-ocrbench" not in stages
    for panel in panels:
        pure = gate[f"eval-calibrate-{panel}"]
        joint = stages[f"eval-distilled_cross_head-{panel}"]
        command = pure["command"]
        assert pure["dependencies"] == ["calibrate"]
        assert command[command.index("--checkpoint") + 1] == stages["calibrate"]["artifact"]
        assert command[command.index("--limit") + 1] == str(panel_sizes[panel])
        assert pure["artifact"] != joint["artifact"]


def test_g0_prepare_freezes_all_rows_of_unequal_heldout_panels(tmp_path):
    import torch

    from scripts.run_pavb_campaign import PANELS, prepare
    from vlm_dflash.utils import read_json, write_json, write_jsonl

    roots = {}
    for name, count in zip((*PANELS, "train"), (2, 3, 1, 1), strict=True):
        root = roots[name] = tmp_path / name
        data = root / "data"
        media = data / "media"
        media.mkdir(parents=True)
        rows = []
        for index in range(count):
            sample = f"{name}-{index}"
            image = sample + ".png"
            (media / image).write_text(sample)
            rows.append({"id": sample, "images": [image], "regen": {"prompt_ids": [1, 2], "answer_ids": [3]}})
        write_json(data / "meta.json", {"media_dir": "media"})
        if name == "train":
            write_jsonl(root / "regen/target_data.jsonl", rows)
        else:
            write_jsonl(data / "data.jsonl", [])
            write_jsonl(data / "val.jsonl", rows)
    checkpoint = tmp_path / "projected.pt"
    torch.save({"algorithm": "dflash", "step": 75000, "draft_config": {
        "dflash_config": {}, "num_hidden_layers": 3,
    }}, checkpoint)
    cfg = tmp_path / "config.json"
    write_json(cfg, {"capture": {"seq_length": 32}})
    work = tmp_path / "work"
    prepare(SimpleNamespace(**roots, work=work, config=cfg, checkpoint=checkpoint, layers=[24, 28, 33],
                            panel_size=None, reference_cache=None, steps=1, epochs=1, accumulation=1,
                            anchors=1, distill_steps=1, seed=42, kl_weight=0.3, visual_budget=128,
                            max_new_tokens=128, update_seconds_cap=None))
    plan = read_json(work / "plan.json")
    assert plan["heldout_examples"] == 6
    for name, expected in zip(PANELS, (2, 3, 1), strict=True):
        assert plan["heldout"][name]["sample_count"] == expected
        command = plan["stages"][f"eval-cross_head-{name}"]["command"]
        assert command[command.index("--limit") + 1] == str(expected)


def test_g0_detects_image_changes_under_the_same_manifest(tmp_path):
    from scripts.run_pavb_campaign import _validate_frozen_inputs
    from vlm_dflash.data.sharegpt import load_sharegpt
    from vlm_dflash.dflash.train_opd import _source_digest
    from vlm_dflash.utils import write_json, write_jsonl

    rows_file, meta_file = tmp_path / "regen/target_data.jsonl", tmp_path / "data/meta.json"
    write_json(meta_file, {"media_dir": "."})
    image = meta_file.parent / "training.png"
    image.write_bytes(b"original-media")
    write_jsonl(rows_file, [{"id": "ocr-1", "images": ["training.png"]}])
    rows, media = load_sharegpt(rows_file, meta_path=meta_file)
    plan = {"frozen_inputs": {}, "source_sha256": {}, "train_root": str(tmp_path),
            "training_dataset_sha256": _source_digest(rows_file, meta_file, rows, media)}
    _validate_frozen_inputs(plan)
    image.write_bytes(b"heldout-sample")
    with pytest.raises(ValueError, match="image bytes changed"):
        _validate_frozen_inputs(plan)


def test_g0_retry_preserves_partial_eval_but_protects_unowned_outputs(tmp_path):
    from scripts.run_pavb_campaign import _archive_failed_stage, _receipt
    from vlm_dflash.utils import read_json, write_json

    name = "eval-per_head-ocrbench"
    path = tmp_path / "eval" / f"{name}.json"
    stage = {"artifact": str(path), "kind": "eval"}
    write_json(path, {"complete": False})
    with pytest.raises(FileExistsError, match="without an allocation receipt"):
        _archive_failed_stage(tmp_path, name, stage)
    assert path.is_file()
    write_json(_receipt(tmp_path, name), {"attempts": [{"returncode": 1}]})
    _archive_failed_stage(tmp_path, name, stage)
    assert not path.exists()
    kept, = path.parent.glob(f"{path.name}.attempt1-*")
    assert read_json(kept) == {"complete": False}
