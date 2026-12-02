from types import SimpleNamespace

import pytest

from scripts import prepare_g2_training_pool as g2
from vlm_dflash.utils import read_json, read_jsonl, write_json, write_jsonl


def test_plan_covers_all_pinned_domains_with_the_existing_base(tmp_path, monkeypatch):
    g0, heldout = tmp_path / "g0", tmp_path / "heldout"
    candidates = []
    for name, count in g2.BASE.items():
        spec = g2.sources.SOURCES[name]
        (g0 / name).mkdir(parents=True)
        write_json(g0 / name / "source_manifest.json", {"source": {"repo": spec.repo, "revision": spec.revision}})
        candidates.extend(SimpleNamespace(row={"id": f"{name}-{i}", "dataset": name}) for i in range(count))
    monkeypatch.setattr(g2, "load_training", lambda *args, **kwargs: (candidates, [], {}))
    monkeypatch.setattr(g2.sources, "load_panel", lambda path, name, digest: ([], [{"name": name}]))
    monkeypatch.setattr(g2.sources, "train_shards", lambda spec: [{"repo": spec.repo}])

    plan = g2.build_plan(g0, heldout, 50000)

    assert set(plan["source_revisions"]) == {"chartqa", "textvqa", "vqav2", "docvqa", "aokvqa"}
    assert sum(plan["targets"].values()) == 50000
    assert sum(plan["additional"].values()) == 40000
    assert plan["pinned_train_shards"]["aokvqa"] == [{"repo": "HuggingFaceM4/the_cauldron"}]


def test_extension_preserves_order_and_validates_the_published_lineage(tmp_path):
    staged, extension = tmp_path / "sealed", tmp_path / "extension"
    rows = [{"id": key} for key in ("base", "second", "third")]
    (staged / "train").mkdir(parents=True)
    write_jsonl(staged / "train/lineage.jsonl", rows)

    g2.stage_regeneration_extension(staged, extension, rows, 1)
    g2.stage_regeneration_extension(staged, extension, rows, 1)
    assert read_jsonl(extension / "data/data.jsonl") == rows[1:]
    manifest = read_json(extension / "source_manifest.json")
    assert (manifest["selected"], manifest["excluded_base_prefix"]) == (2, 1)
    assert set(manifest["files"]) == {"data/data.jsonl", "data/meta.json", "lineage.jsonl"}

    write_jsonl(extension / "lineage.jsonl", rows[:2])
    with pytest.raises(ValueError, match="lineage changed"):
        g2.stage_regeneration_extension(staged, extension, rows, 1)
