"""Adapters for the pinned SpecForge MMFlash and vLLM Speculators trainers."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p0_competitor_driver import load_request, metadata, model_context, publish_checkpoint, training_rows
from vlm_dflash.utils import append_jsonl, read_json, read_jsonl, sha256_file, write_json


def upstream_stage(request, args):
    if args.checkout is None:
        raise ValueError(f"{request['method']} requires the pinned upstream --checkout.")
    checkout = args.checkout.resolve()
    method_path = checkout / "src" if request["method"] == "speculators_dflash" else checkout
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(method_path), str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
    )}
    subprocess.run([args.method_python or sys.executable, str(Path(__file__).resolve()),
                    "--checkout", str(checkout)], cwd=checkout, env=environment, check=True)


def prepare_mmflash(request, plan, cfg, contract, identity):
    import torch
    from specforge.data.visual_kl import visual_kl_per_token
    from specforge.data.visual_score import VisualScoreTable, fingerprint_input_ids
    from vlm_dflash.data.sharegpt import row_image_names, row_is_multi_turn, row_question
    from vlm_dflash.dflash.train_opd import build_target_inputs
    from vlm_dflash.target.load import load_target
    from vlm_dflash.target.prompts import render_conversation, strip_image_placeholder
    from vlm_dflash.target.sample_capture import prepare_sample_record

    rows, media = training_rows(request, plan)
    work = Path(request["work_dir"])
    features = work / "features"
    features.mkdir(parents=True, exist_ok=False)
    target, processor = load_target(cfg, contract, device="cuda:0")
    layers = identity["draft_layer_ids"]
    seq_length = cfg.get("capture", {}).get("seq_length", 2048)
    block = cfg["drafter"]["block_size"]
    scores_path = work / "visual-kl.jsonl"
    ids = []
    tokens = 0
    for index, row in enumerate(rows):
        key = row["id"]
        if row_is_multi_turn(row) or len(row_image_names(row)) != 1:
            raise ValueError(f"SpecForge Visual-KL requires a single-turn, single-image row: {key!r}.")
        prepared = prepare_sample_record(processor, row, media, seq_length=seq_length)
        row_meta = prepared["meta"]
        mask = row_meta["loss_mask"].long().tolist()
        if sum(mask) < 2 * block:
            raise ValueError(f"SpecForge Visual-KL row {key!r} has fewer than {2 * block} supervised tokens.")
        seen = build_target_inputs(target, prepared, "cuda:0")
        prompt = render_conversation(processor, [{"role": "user", "content": [
            {"type": "text", "text": strip_image_placeholder(row_question(row))}]}], add_generation_prompt=True)
        blind = processor(text=[prompt], return_tensors="pt")
        answer = prepared["full_ids"][row_meta["prompt_len"]:].unsqueeze(0)
        blind_ids = torch.cat((blind["input_ids"], answer), dim=1).to("cuda:0")
        blind = {"input_ids": blind_ids, "attention_mask": torch.ones_like(blind_ids)}
        kl, entropy, hidden = visual_kl_per_token(target, seen, blind, mask, target_layer_ids=layers)
        input_ids = prepared["full_ids"]
        append_jsonl(scores_path, {"id": str(key), "n_tokens": len(mask), "n_loss": len(kl),
                                   "fp": fingerprint_input_ids(input_ids.tolist()), "mask_fp": fingerprint_input_ids(mask),
                                   "kl": [round(x, 6) for x in kl.tolist()],
                                   "entropy": [round(x, 6) for x in entropy.tolist()]})
        torch.save({"input_ids": input_ids, "loss_mask": torch.tensor(mask), "hidden_states": hidden},
                   features / f"{index:08d}.ckpt")
        ids.append(key)
        tokens += len(kl)
    table = VisualScoreTable.load(scores_path)
    for index, key in enumerate(ids):
        path = features / f"{index:08d}.ckpt"
        raw = torch.load(path, map_location="cpu", weights_only=True)
        raw["visual_score"] = torch.tensor(table.channel(str(key), raw["input_ids"].tolist(), raw["loss_mask"].tolist()))
        torch.save(raw, path)
    write_json(work / "preparation-index.json", ids)
    write_json(request["result_output"], {
        **metadata(request, identity), "visual_kl": {
            "with_image_rows": len(ids), "without_image_rows": len(ids), "scored_response_tokens": tokens,
            "score_sha256": sha256_file(scores_path),
        }, "feature_index_sha256": sha256_file(work / "preparation-index.json"),
    })


def prepare_speculators(request, plan, cfg, contract, identity):
    """Write upstream Arrow/safetensors inputs without re-rendering stored answers."""
    import torch
    from datasets import Dataset
    from safetensors.torch import save_file
    from speculators.data_generation.offline import check_hidden_states
    from vlm_dflash.dflash.train_opd import build_target_inputs
    from vlm_dflash.target.load import load_target
    from vlm_dflash.target.sample_capture import prepare_sample_record

    rows, media = training_rows(request, plan)
    work = Path(request["work_dir"])
    data_path = work / "speculators-data"
    data_path.mkdir(parents=True, exist_ok=False)
    target, processor = load_target(cfg, contract, device="cuda:0")
    layers = identity["draft_layer_ids"]
    decoder = target.model.language_model
    records = []
    seq_length = cfg.get("capture", {}).get("seq_length", 2048)
    blocks = [decoder.layers[layer] for layer in layers]
    with torch.inference_mode():
        for index, row in enumerate(rows):
            prepared = prepare_sample_record(processor, row, media, seq_length=seq_length)
            ids = prepared["full_ids"].contiguous()
            mask = prepared["meta"]["loss_mask"].long().tolist()
            if len(ids) < 2 or not any(mask[1:]):
                raise ValueError(f"Speculators row {row['id']!r} has no supervised next token.")
            values = {}

            def capture(module, _args, output):
                values[module] = (output[0] if isinstance(output, tuple) else output)[0]

            hooks = [module.register_forward_hook(capture) for module in blocks]
            try:
                output = target.model(**build_target_inputs(target, prepared, "cuda:0"), use_cache=False,
                                      return_dict=True)
            finally:
                for hook in hooks:
                    hook.remove()
            layers_hidden = [values[module] for module in blocks]
            layers_hidden.append(output.last_hidden_state[0])
            hidden = torch.stack(layers_hidden, dim=1).cpu().contiguous()
            directory = data_path / "hidden_states"
            directory.mkdir(parents=True, exist_ok=True)
            payload = {"hidden_states": hidden, "token_ids": ids}
            check_hidden_states(payload, ids.tolist())
            save_file(payload, directory / f"hs_{index}.safetensors")
            records.append({"input_ids": ids.tolist(), "loss_mask": mask, "seq_len": len(mask)})
    temporary = work / "speculators-arrow"
    Dataset.from_list(records).with_format("torch").save_to_disk(str(temporary))
    for entry in temporary.iterdir():
        entry.rename(data_path / entry.name)
    temporary.rmdir()
    ids_path = work / "preparation-index.json"
    write_json(ids_path, [row["id"] for row in rows])
    write_json(request["result_output"], {
        **metadata(request, identity), "feature_rows": len(rows), "feature_index_sha256": sha256_file(ids_path),
        "hidden_states_backend": "Speculators FileTransfer input captured by the frozen HF target",
    })


class OptimizerJournal:
    def __init__(self, request, identity, ids):
        self.request = request
        self.identity = identity
        self.ids = ids
        self.steps = request.get("training_step_targets", {})
        self.thresholds = request.get("training_wall_second_targets", {})
        self.remaining = set(self.steps) | set(self.thresholds)
        self.start = time.monotonic()
        self.step = 0
        self.path = Path(request["training_rows_output"])
        if self.path.exists():
            raise FileExistsError(self.path)

    def commit(self, step, indices, save):
        import torch

        if step != self.step + 1 or not indices:
            raise ValueError("Upstream optimizer boundaries must report consecutive, nonempty batches.")
        torch.cuda.synchronize()
        for index in indices:
            append_jsonl(self.path, {"step": step, "id": self.ids[index]})
        self.step = step
        elapsed = time.monotonic() - self.start
        points = [label for label in sorted(self.remaining)
                  if self.steps.get(label) == step or elapsed >= self.thresholds.get(label, float("inf"))]
        if points:
            folder, engine = save(step)
            self.publish(points, step, folder, engine)
            self.remaining.difference_update(points)
        return "100" in points and bool(self.thresholds)

    def finish(self, folder, engine):
        if not self.step:
            raise ValueError("Upstream trainer did not commit an optimizer update.")
        self.publish(["final"], self.step, folder, engine)
        write_json(self.request["result_output"], {**metadata(self.request, self.identity), "steps": self.step})

    def publish(self, points, step, folder, engine):
        work = Path(self.request["work_dir"])
        files = sorted(p for p in folder.iterdir() if p.is_file())
        if not (folder / "config.json").is_file() or not any(p.suffix == ".safetensors" for p in files):
            raise ValueError("Native optimizer milestone is missing its model config or safetensors.")
        publish_checkpoint(self.request, self.identity, points, step, files,
                           format=engine, draft_directory=str(folder.relative_to(work)))


def specforge_train(request, plan, cfg, contract, identity, ids, checkout):
    import torch
    import yaml
    from specforge.application import resolve_run
    from specforge.cli import _train
    from specforge.config import load_config
    from specforge.training.controller import TrainerController
    from vlm_dflash.dflash.factory import build_draft_config

    work = Path(request["work_dir"])
    train = cfg["train"]
    recipe = yaml.safe_load((checkout / "examples/configs/offline/colocated/qwen3.5-4b-mmflash-a100.yaml").read_text())
    draft_cfg = build_draft_config(contract, cfg).to_dict()
    draft_cfg.pop("auto_map", None)
    draft_cfg["architectures"] = ["DFlashDraftModel"]
    draft_cfg["dflash_config"] = {"mask_token_id": identity["mask_token_id"],
                                   "target_layer_ids": identity["draft_layer_ids"]}
    draft_cfg["num_target_layers"] = contract["text"]["num_target_layers"]
    draft_cfg["tie_word_embeddings"] = False
    # The upstream DFlash trainer positions the standalone Qwen3 draft in 1D.
    rope = dict(draft_cfg.get("rope_parameters") or {})
    for field in ("mrope_section", "mrope_interleaved"):
        rope.pop(field, None)
    if rope:
        draft_cfg["rope_parameters"] = rope
    draft_cfg.pop("rope_scaling", None)
    draft_path = work / "draft-config.json"
    write_json(draft_path, draft_cfg)
    recipe["model"].update(target_model_path=identity["target_model_path"], draft_model_config=str(draft_path),
                           torch_dtype=cfg["target"].get("dtype", "bfloat16"))
    recipe["data"].update(hidden_states_path=str(work / "features"),
                          max_length=cfg.get("capture", {}).get("seq_length", 2048), chat_template="qwen3-instruct")
    recipe["training"].update(
        seed=request["initialization"]["seed"], num_epochs=plan["epochs"], max_steps=plan["steps"],
        save_interval=0, accumulation_steps=plan["grad_accumulation_steps"], num_anchors=plan["anchors"],
        learning_rate=train.get("lr", 6e-4), warmup_ratio=train.get("warmup_ratio", 0.04),
    )
    recipe.update(run_id="p0-mmflash", output_dir=str(work / "specforge-trainer"))
    path = work / "specforge.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    os.environ["SPECFORGE_DEVICE"] = "cuda"
    journal = OptimizerJournal(request, identity, ids)
    fit = TrainerController.fit
    active = None

    def save(controller, step):
        folder = work / "native-checkpoints" / str(step)
        if not folder.exists():
            from safetensors.torch import save_file

            with torch.no_grad():
                states = controller.core.strategy.checkpoint_state_filter(controller.core.backend._module_state_dict())
                if not states:
                    raise ValueError("SpecForge did not expose its trained draft weights.")
                folder.mkdir(parents=True)
                save_file({key: val.detach().cpu().contiguous() for key, val in states.items()},
                          folder / "model.safetensors")
                write_json(folder / "config.json", draft_cfg)
        return folder, "sglang"

    def fit_with_journal(controller, stream):
        nonlocal active
        active = controller
        if controller.ack_fn is not None or controller.async_ack:
            raise ValueError("The SpecForge P0 integration expects the offline synchronous trainer.")

        def ack(sample_ids, step):
            indices = [int(sample_id.rsplit(":", 1)[-1]) for sample_id in sample_ids]
            if journal.commit(step, indices, lambda current: save(controller, current)):
                controller.max_steps = step

        controller.ack_fn = ack
        result = fit(controller, stream)
        journal.finish(*save(controller, journal.step))
        return result

    with patch.object(TrainerController, "fit", fit_with_journal):
        _train(resolve_run(load_config(str(path))))
    if active is None:
        raise ValueError("SpecForge did not run its offline optimizer.")


def speculators_train(request, plan, cfg, identity, ids):
    import numpy as np
    from speculators.train import cli
    from speculators.train.config import TrainConfig
    from speculators.train.data import ArrowDataset, SpeculatorsDataset
    from speculators.train.dataloader import _setup_dataloader
    from speculators.train.hidden_states_source import OfflineHiddenStatesSource
    from speculators.train.trainer import Trainer

    work = Path(request["work_dir"])
    train = cfg["train"]
    cfg_args = [
        "--verifier-name-or-path", identity["target_model_path"], "--data-path", str(work / "speculators-data"),
        "--save-path", str(work / "speculators-trainer"), "--log-dir", str(work / "speculators-logs"),
        "--on-missing", "raise", "--num-workers", "0", "--epochs", str(plan["epochs"]),
        "--total-seq-len", str(cfg.get("capture", {}).get("seq_length", 2048)), "--speculator-type", "dflash",
        "--num-layers", str(cfg["drafter"]["num_hidden_layers"]), "--block-size", str(cfg["drafter"]["block_size"]),
        "--full-attention-indices", *map(str, range(cfg["drafter"]["num_hidden_layers"])),
        "--max-anchors", str(plan["anchors"]), "--mask-token-id", str(identity["mask_token_id"]),
        "--target-layer-ids", *[str(layer + 1) for layer in identity["draft_layer_ids"]],
        "--gradient-accumulation-steps", str(plan["grad_accumulation_steps"]),
        "--scheduler-total-steps", str(plan["steps"]), "--max-steps", str(plan["steps"]),
        "--scheduler-type", "cosine", "--lr", str(train.get("lr", 6e-4)),
        "--weight-decay", str(train.get("weight_decay", 0.0)),
        "--scheduler-warmup-ratio", str(train.get("warmup_ratio", 0.04)),
        "--seed", str(request["initialization"]["seed"]), "--no-resume-from-checkpoint",
    ]
    journal = OptimizerJournal(request, identity, ids)
    get_items = SpeculatorsDataset.__getitems__
    train_epoch = Trainer.train_epoch
    active = None
    pending = []

    def exact_loader(**options):
        # The upstream loader always reserves a fraction for validation. P0 uses a
        # separate frozen validation panel and one row per microbatch.
        records = ArrowDataset(options["data_path"], train_ratio=1.0, split="train")
        dataset = SpeculatorsDataset(
            options["total_seq_len"], records,
            OfflineHiddenStatesSource(transfer=options["transfer"], on_missing="raise"),
            options["hidden_size"], options["hidden_states_dtype"], options["num_target_layers"], options["preprocess"],
        )
        loader = _setup_dataloader(dataset, options["total_seq_len"], num_workers=0, seed=options["seed"])
        sampler = loader.batch_sampler
        sampler._generate_batches = lambda epoch: [np.asarray([index]) for index in
                                                   np.random.default_rng(options["seed"] + epoch).permutation(len(records))]
        return loader, None

    def observed_get_items(dataset, indices):
        result = get_items(dataset, indices)
        if result["error_records"]:
            raise ValueError("Speculators did not load every requested frozen reference.")
        pending.extend(int(index) for index in indices)
        return result

    def save(trainer, step):
        folder = work / "native-checkpoints" / str(step)
        if not folder.exists():
            model = getattr(trainer.model, "module", trainer.model)
            model.save_pretrained(str(folder))
        return folder, "vllm"

    def observed_epoch(trainer, epoch, *, step_callback=None):
        nonlocal active
        active = trainer
        if trainer.config.max_steps is not None and trainer.global_step >= trainer.config.max_steps:
            return

        def commit():
            if journal.commit(trainer.global_step, pending, lambda current: save(trainer, current)):
                trainer.config = trainer.config._replace(max_steps=trainer.global_step)
            pending.clear()
            if step_callback is not None:
                step_callback()

        return train_epoch(trainer, epoch, step_callback=commit)

    with (patch.object(cli, "create_train_val_loaders", exact_loader),
          patch.object(SpeculatorsDataset, "__getitems__", observed_get_items),
          patch.object(Trainer, "train_epoch", observed_epoch)):
        cli.main(TrainConfig.resolve(cfg_args))
    if pending or active is None:
        raise ValueError("Speculators finished without committing every loaded reference.")
    journal.finish(*save(active, journal.step))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    args = parser.parse_args()
    request, plan = load_request()
    cfg, contract, identity = model_context(plan)
    if request["method"] not in {"specforge_mmflash", "speculators_dflash"}:
        raise ValueError("Select a supported pinned upstream P0 method.")
    mmflash = request["method"] == "specforge_mmflash"
    if request["stage"] == "prepare":
        prepare = prepare_mmflash if mmflash else prepare_speculators
        prepare(request, plan, cfg, contract, identity)
        return
    if request["stage"] != "train":
        raise ValueError("The upstream worker handles preparation and training only.")
    work = Path(request["work_dir"])
    index_path = work / "preparation-index.json"
    prep = read_json(work / "preparation.json")
    ids = read_json(index_path)
    if (prep["feature_index_sha256"] != sha256_file(index_path) or ids != plan["eligible_train_ids"]
            or prep["target_identity"] != identity or prep["campaign_sha256"] != request["campaign_sha256"]):
        raise ValueError("The upstream preparation does not match the frozen training records and target.")
    if mmflash:
        specforge_train(request, plan, cfg, contract, identity, ids, args.checkout)
    else:
        speculators_train(request, plan, cfg, identity, ids)


if __name__ == "__main__":
    main()
