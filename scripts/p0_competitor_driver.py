#!/usr/bin/env python3
"""Execute a built-in P0_STAGE_REQUEST using the method's real trainer and engine."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vlm_dflash.utils import append_jsonl, read_json, sha256_file, sha256_json, write_json, write_jsonl


def load_request():
    path = os.environ.get("P0_STAGE_REQUEST")
    if not path or not Path(path).is_absolute():
        raise ValueError("Set P0_STAGE_REQUEST to the absolute request JSON path.")
    request = read_json(path)
    if sha256_file(request["plan_path"]) != request["campaign_sha256"]:
        raise ValueError("P0 stage request does not match its frozen plan.")
    plan = read_json(request["plan_path"])
    for name in ("rows", "meta"):
        path_key, digest_key = f"train_{name}_path", f"train_{name}_sha256"
        if (request[path_key] != plan[path_key] or request[digest_key] != plan[digest_key]
                or sha256_file(request[path_key]) != plan[digest_key]):
            raise ValueError(f"P0 stage input {name} changed.")
    return request, plan


def metadata(request, identity):
    return {key: request[key] for key in (
        "campaign_sha256", "train_rows_sha256", "train_meta_sha256", "initialization",
    )} | {"target_identity": identity}


def publish_checkpoint(request, identity, points, step, files, **extra):
    work = Path(request["work_dir"])
    hashes = {str(path.relative_to(work)): sha256_file(path) for path in files}
    if not hashes or step < 1:
        raise ValueError("A training milestone needs trained weights and a positive optimizer step.")
    for point in points:
        marker = Path(request["milestone_directory"]) / f"{point}.json"
        if marker.exists():
            raise FileExistsError(marker)
        write_json(marker, {**metadata(request, identity), "step": step, "checkpoint_files": hashes, **extra})


def model_context(plan):
    from vlm_dflash.config import load_config
    from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
    from vlm_dflash.provenance import identity_from_contract

    cfg = load_config(plan["config_path"])
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    identity = identity_from_contract(contract)
    if contract["target"]["model_type"] != "qwen3_vl":
        raise ValueError("These P0 adapters are scoped to the frozen Qwen3-VL target.")
    return cfg, contract, identity


def training_rows(request, plan):
    from vlm_dflash.data.sharegpt import load_sharegpt

    rows, media = load_sharegpt(request["train_rows_path"], meta_path=request["train_meta_path"])
    by_id = {row["id"]: row for row in rows}
    ids = plan["eligible_train_ids"]
    if len(by_id) != len(rows) or len(set(ids)) != len(ids):
        raise ValueError("P0 record IDs must be unique.")
    return [by_id[sample_id] for sample_id in ids], media


def edr_train(request, plan, identity):
    from vlm_dflash.utils import read_jsonl

    work = Path(request["work_dir"])
    run = work / "edr"
    journal = Path(request["training_rows_output"])
    if journal.exists() or run.exists():
        raise FileExistsError("DFlash-EDR expects a fresh training directory.")
    rows, media = training_rows(request, plan)
    dataset = work / "edr-input"
    meta = read_json(request["train_meta_path"])
    # Use the original corpus and metadata byte-for-byte when every row is eligible.
    original = Path(request["train_rows_path"])
    source = original.parent.parent
    if (len(rows) != len(read_jsonl(original)) or
            source / "data" / "meta.json" != Path(request["train_meta_path"])):
        write_jsonl(dataset / "regen" / "target_data.jsonl", rows)
        write_json(dataset / "data" / "meta.json", {**meta, "media_dir": str(media.resolve())})
        source = dataset

    initial = Path(request["plan_path"]).parent / "random-init.pt"
    if not initial.is_file():
        from scripts.init_dflash_reference import initialize
        initialize(plan["config_path"], initial, seed=request["initialization"]["seed"],
                   overrides=["drafter.attention_backend=sdpa"])
    targets = request.get("training_wall_second_targets", {})
    step_targets = request.get("training_step_targets", {})
    accumulation = plan["grad_accumulation_steps"]
    argv = [
        sys.executable, "-m", "vlm_dflash", "train-opd", "--config", plan["config_path"],
        "--dataset-run", str(source), "--checkpoint", str(initial), "--run-dir", str(run),
        "--objective", "edr", "--teacher-hidden-capture", "selected", "--anchors", str(plan["anchors"]),
        "--steps", str(plan["steps"]), "--save-weights-only",
        "--set", "drafter.attention_backend=sdpa",
        "--set", f"train.seed={request['initialization']['seed']}",
        "--set", f"train.grad_accumulation_steps={accumulation}",
    ]
    if targets:
        argv.extend(["--time-budget-seconds", str(max(targets.values())),
                     "--time-milestones-seconds", *map(str, targets.values())])
    if step_targets:
        argv.extend(["--checkpoint-milestone-steps", *map(str, sorted(set(step_targets.values())))])
    directory = run / "train"
    source_log = directory / "train_log.jsonl"
    seen = 0
    pending = {}
    allowed = {row["id"] for row in rows}
    journal.parent.mkdir(parents=True, exist_ok=True)

    def observe(stream=None):
        nonlocal seen
        if stream is not None:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(offset)
                    break
                update = json.loads(line)
                seen += 1
                if update["step"] != seen:
                    raise ValueError("DFlash-EDR's committed optimizer steps are not consecutive.")
                ids = [batch["id"] for batch in update["micro_batches"]]
                if not ids or set(ids) - allowed:
                    raise ValueError("DFlash-EDR trained on a reference outside the frozen corpus.")
                for sample_id in ids:
                    append_jsonl(journal, {"step": seen, "id": sample_id})
                crossed = {item["target_seconds"] for item in update["time_milestones"]}
                points = [label for label, target in targets.items() if target in crossed]
                points.extend(label for label, step in step_targets.items() if step == seen)
                if points:
                    pending[seen] = (points, directory / update["milestone_checkpoint"])
        for step, (points, path) in list(pending.items()):
            if path.is_file():
                publish_checkpoint(request, identity, points, step, [path], format="repo_dflash")
                del pending[step]

    stream = None
    with subprocess.Popen(argv, cwd=ROOT) as training:
        try:
            while True:
                if stream is None and source_log.is_file():
                    stream = source_log.open()
                observe(stream)
                if training.poll() is not None:
                    break
                time.sleep(0.15)
            if training.returncode:
                raise subprocess.CalledProcessError(training.returncode, argv)
            if stream is None and source_log.is_file():
                stream = source_log.open()
            observe(stream)
        finally:
            if stream is not None:
                stream.close()
            if training.poll() is None:
                training.terminate()
    if pending or not seen:
        raise ValueError("DFlash-EDR ended without the logged training checkpoints.")
    summary = read_json(directory / "train_summary.json")
    if summary["stopped_at"] != seen or summary["objective"] != "edr":
        raise ValueError("DFlash-EDR training summary does not identify the committed EDR update.")
    publish_checkpoint(request, identity, ["final"], seen, [directory / "ckpt_final.pt"], format="repo_dflash")
    write_json(request["result_output"], {**metadata(request, identity), "steps": seen, "objective": "edr"})


def prepare_native_inputs(request, plan, cfg, contract, identity, args, draft):
    from transformers import AutoProcessor
    from scripts.benchmark_shared_visual_generate import heldout_panel
    from scripts.p0_competitor_native import image_inputs
    from vlm_dflash.adapters import adapter_for_contract
    from vlm_dflash.data.sharegpt import row_is_multi_turn, row_question
    from vlm_dflash.eval.native import target_stop_token_ids
    from vlm_dflash.target.prompts import messages_from_row, render_conversation, render_prompt

    adapter = adapter_for_contract(contract)
    target = contract["target"]["model_path"]
    processor = AutoProcessor.from_pretrained(target, local_files_only=True, **adapter.processor_kwargs(contract))
    adapter.finalize_processor(processor, contract)
    panel, _, dataset = heldout_panel(Path(request["panel"]["path"]), plan["panel_size"])
    if dataset != request["panel"]["provenance"]:
        raise ValueError("Native evaluation panel differs from the frozen dataset.")
    items = []
    for row, images in panel:
        item = {"id": row["id"], "images": images}
        if row_is_multi_turn(row):
            last_user = max(index for index, turn in enumerate(row["conversations"])
                            if turn.get("from", "").lower() in {"human", "user"})
            messages, image_indices = messages_from_row(row, upto=last_user + 1)
            item["images"] = [images[index] for index in image_indices]
            item["prompt"] = render_conversation(processor, messages, add_generation_prompt=True)
        else:
            item["prompt"] = render_prompt(processor, row_question(row))
        loaded = image_inputs(item)
        item["expected_prompt_ids"] = processor(text=[item["prompt"]], images=loaded,
                                                return_tensors="pt")["input_ids"][0].tolist()
        item["reported_images"] = images
        items.append(item)
    block = int(cfg["drafter"]["block_size"])
    return {
        "target": target, "draft": str(draft), "stop_token_ids": target_stop_token_ids(target),
        "dtype": cfg["target"].get("dtype", "bfloat16"), "block_size": block,
        "max_images": max(len(item["images"]) for item in items), "items": items,
        "pixels": {"min_pixels": identity["image_min_pixels"], "max_pixels": identity["image_max_pixels"]},
        "max_new_tokens": request["max_new_tokens"], "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": max(len(item["expected_prompt_ids"]) for item in items) + request["max_new_tokens"] + block,
    }


def native_eval(request, plan, cfg, contract, identity, args):
    from scripts.p0_competitor_native import audit_native_outputs, engine_draft_config, sanitize_vllm_draft_config

    engine = args.native_engine or "vllm"
    result_path = Path(request["result_output"])
    if result_path.exists():
        raise FileExistsError(result_path)
    output_dir = Path(mkdtemp(prefix=f"{result_path.stem}-", dir=result_path.parent))
    work = Path(request["work_dir"])
    marker = request["checkpoint"]
    if marker["target_identity"] != identity or marker["initialization"] != request["initialization"]:
        raise ValueError("Native evaluation checkpoint target or initialization differs from the frozen plan.")
    files = marker["checkpoint_files"]
    if sha256_json(files) != request["checkpoint_digest"] or any(
        not (work / name).resolve().is_relative_to(work) or sha256_file(work / name) != digest
        for name, digest in files.items()
    ):
        raise ValueError("Native evaluation checkpoint differs from its milestone digest.")
    source_engine = marker["format"]
    if source_engine == "repo_dflash":
        from vlm_dflash.export.hf import export_run
        from vlm_dflash.export.vllm_bridge import export_vllm_draft

        checkpoint, = (work / name for name in files)
        export = export_run(checkpoint.parent.parent, checkpoint=checkpoint.name, out_dir=output_dir / "repo")
        source = output_dir / "vllm-draft"
        export_vllm_draft(export, source, target_path=identity["target_model_path"], copy_weights=False)
        os.link(export / "model.safetensors", source / "model.safetensors")
        source_engine = "vllm"
        weights = [source / "model.safetensors"]
    else:
        source = work / marker["draft_directory"]
        if str((source / "config.json").relative_to(work)) not in files:
            raise ValueError("Native draft directory is absent from the hashed checkpoint.")
        weights = [work / name for name in files
                   if (work / name).parent == source and name.endswith((".safetensors", ".safetensors.index.json"))]
    draft = source
    if source_engine != engine:
        draft = output_dir / "adapted-draft"
        draft.mkdir()
        config = engine_draft_config(read_json(source / "config.json"), source_engine, engine,
                                     target=identity["target_model_path"], block=int(cfg["drafter"]["block_size"]))
        if engine == "vllm":
            config, _ = sanitize_vllm_draft_config(config)
        write_json(draft / "config.json", config)
        for path in weights:
            os.link(path, draft / path.name)
    elif engine == "vllm":
        sanitized, changed = sanitize_vllm_draft_config(read_json(source / "config.json"))
        if changed:
            draft = output_dir / "adapted-draft"
            draft.mkdir()
            write_json(draft / "config.json", sanitized)
            for path in weights:
                os.link(path, draft / path.name)
    value = prepare_native_inputs(request, plan, cfg, contract, identity, args, draft)
    packet = output_dir / "inputs.json"
    write_json(packet, value)
    reports = []
    for arm in ("ar", "sd"):
        path = output_dir / f"{arm}.json"
        command = [args.engine_python or sys.executable, str(ROOT / "scripts/p0_competitor_native.py"),
                   "--engine", engine, "--input", str(packet), "--output", str(path)]
        if arm == "sd":
            command.append("--speculative")
        subprocess.run(command, cwd=ROOT, check=True)
        reports.append(read_json(path))
    ar, sd = reports
    require_exact = bool(getattr(args, "require_token_exact", False))
    samples, audit = audit_native_outputs(value["items"], ar["samples"], sd["samples"],
                                          require_token_exact=require_exact)
    write_json(output_dir / "parity.json", audit)
    if audit["failed"]:
        raise ValueError(f"Native evaluation failed for {audit['failed']}/{audit['measured']} rows. See {output_dir / 'parity.json'}")
    total_tokens = sum(len(row["output_tokens"]) for row in samples)
    total_rounds = sum(row["verify_steps"] for row in samples)
    payload = {
        "campaign_sha256": request["campaign_sha256"], "checkpoint_digest": request["checkpoint_digest"],
        "method": request["method"], "checkpoint_step": marker["step"], "target_identity": identity,
        "dataset": request["panel"]["provenance"], "native_engine": engine,
        "native_engine_version": sd["engine_version"], "max_new_tokens": request["max_new_tokens"],
        "temperature": request["temperature"], "stop_token_ids": value["stop_token_ids"],
        "mean_al": total_tokens / total_rounds, "parity_audit": audit, "samples": samples,
        "native_artifacts": str(output_dir.relative_to(work)),
    }
    if all("target_wall_seconds" in row and "speculative_wall_seconds" in row for row in samples):
        ar_sec = sum(row["target_wall_seconds"] for row in samples)
        sd_sec = sum(row["speculative_wall_seconds"] for row in samples)
        ar_tokens = sum(len(row["target_tokens"]) for row in samples)
        payload.update(
            ar_wall_seconds=ar_sec, sd_wall_seconds=sd_sec,
            ar_tokens_per_second=ar_tokens / ar_sec if ar_sec > 0 else 0.0,
            sd_tokens_per_second=total_tokens / sd_sec if sd_sec > 0 else 0.0,
            speedup=(total_tokens / sd_sec) / (ar_tokens / ar_sec) if ar_sec > 0 and sd_sec > 0 and ar_tokens > 0 else 0.0,
        )
    write_json(result_path, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="Clean pinned SpecForge or Speculators checkout")
    parser.add_argument("--method-python", help="Python with the pinned training package installed")
    parser.add_argument("--engine-python", help="Python with the native serving engine installed")
    parser.add_argument("--native-engine", choices=("sglang", "vllm"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--require-token-exact", action="store_true")
    args = parser.parse_args()
    request, plan = load_request()
    if request["allocated_gpu_count"] != 1:
        raise ValueError("P0 built-in competitor drivers require a single allocated GPU.")
    stage = request["stage"]
    if stage.startswith("eval-"):
        cfg, contract, identity = model_context(plan)
        native_eval(request, plan, cfg, contract, identity, args)
    elif request["method"] == "dflash_edr":
        if stage != "train":
            raise ValueError("The in-repo EDR driver only requires the train allocation.")
        _, _, identity = model_context(plan)
        edr_train(request, plan, identity)
    else:
        from scripts.p0_competitor_upstream import upstream_stage
        upstream_stage(request, args)


if __name__ == "__main__":
    main()
