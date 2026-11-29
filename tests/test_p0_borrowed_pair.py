from types import SimpleNamespace

import pytest

from vlm_dflash.utils import read_json, write_json, write_jsonl


def test_plan_pairs_random_seed_and_rejects_training_image_overlap(tmp_path, monkeypatch):
    from scripts import run_p0_borrowed_pair as campaign

    monkeypatch.setattr(campaign, "MIN_TRAIN", 2)
    root = tmp_path / "training"
    (root / "data").mkdir(parents=True)
    (root / "regen").mkdir()
    write_json(root / "data/meta.json", {"media_dir": "."})
    (root / "data/sample.png").write_bytes(b"training bytes")
    write_jsonl(root / "regen/target_data.jsonl", [
        {"id": name, "images": ["sample.png"], "regen": {"prompt_ids": [1, 2], "answer_ids": [3]}}
        for name in ("ocr-1", "chartqa-1")
    ])
    cfg = tmp_path / "config.json"
    write_json(cfg, {"drafter": {"num_hidden_layers": 3}})
    args = SimpleNamespace(config=cfg, train=root, work=tmp_path / "p0", visual_budget=128, steps=None, panel_size=1,
                           seed=42, **{name: tmp_path / name for name in campaign.PANELS})
    monkeypatch.setattr(campaign, "heldout_panel", lambda *args: (
        [({"id": "eval"}, [{"sha256": campaign.sha256_file(root / "data/sample.png")}])], None, {},
    ))
    with pytest.raises(ValueError, match="share image bytes"):
        campaign.prepare(args)
    monkeypatch.setattr(campaign, "heldout_panel", lambda *args: (
        [({"id": "eval"}, [{"sha256": "a" * 64}])], None, {},
    ))
    campaign.prepare(args)
    plan = read_json(args.work / "plan.json")
    assert plan["eligible_train_count"] == plan["steps"] == 2
    projected, borrowed = (plan["commands"][f"train-{arm}"] for arm in campaign.ARMS)
    assert projected[projected.index("--checkpoint") + 1] == borrowed[borrowed.index("--checkpoint") + 1]
    assert borrowed[borrowed.index("--borrowed-visual-layers") + 1:][:3] == ["24", "28", "33"]
    assert projected[projected.index("--projected-visual-budget") + 1] == borrowed[borrowed.index("--borrowed-visual-budget") + 1]
    assert plan["commands"]["eval-borrowed-ocrbench"][-1] == "borrowed_sdpa"
