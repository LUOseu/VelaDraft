"""Guard the unified weights-only continuation and its paired native AL audit."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from vlm_dflash.utils import sha256_file


REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = Path("/tmp/vela_serve_v3")
ASSETS = Path("/tmp/vela-g0-ssd-20261130.q9cdF7")
EXPERIMENT = Path("/home/lyh/vela-g0-scale-20261130")
DISK_FLOOR = 10_000_000_000
EXPORT_FLOOR = 8_000_000_000
WRITE_MARGIN = 256_000_000
IMAGE_PANELS = ("chartqa", "ocrbench", "allava")
VIDEO_IDS = ("316", "555")
VIDEO_AUDIT_TOKENS = (16384, 32768)
SMOKE_UPDATES = 20
FULL_UPDATES = 500
FULL_LIMIT_SECONDS = 3000
REDUCED_BUDGET_SECONDS = 2700
RATIO = 0.5


def load_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def number(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"Invalid {label}.")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"Invalid {label}.")
    return value


def training_plan(smoke):
    """Price a balanced continuation from the synchronized optimizer journal."""
    if smoke["updates"] != SMOKE_UPDATES:
        raise ValueError(f"The estimate requires exactly {SMOKE_UPDATES} complete smoke updates.")
    elapsed = number(smoke["completed_update_wall_seconds"], "smoke update wall time", positive=True)
    mean = elapsed / SMOKE_UPDATES
    projected_full = mean * FULL_UPDATES
    selected = FULL_UPDATES
    if projected_full > FULL_LIMIT_SECONDS:
        selected = min(FULL_UPDATES - 2, 2 * (math.floor(REDUCED_BUDGET_SECONDS / mean) // 2))
        if selected < SMOKE_UPDATES:
            raise ValueError(f"The reduced budget cannot support at least {SMOKE_UPDATES} balanced updates.")
    return {
        "smoke_checkpoint_sha256": smoke["checkpoint_sha256"], "smoke_updates": SMOKE_UPDATES,
        "smoke_mean_seconds_per_update": mean, "projected_500_update_seconds": projected_full,
        "selected_updates": selected, "projected_selected_update_seconds": mean * selected,
        "policy": "full_at_3000s_or_less_else_even_floor_2700s",
    }


def validate_training(run, *, steps, parent_sha256, max_peak_bytes, max_step_seconds,
                      image_cache_sha256=None, expected_max_lr=None):
    directory = run / "train"
    checkpoint = directory / "ckpt_final.pt"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError("The stage needs complete final checkpoint weights.")
    summary = load_json(directory / "train_summary.json")
    lineage = summary["run"]
    options = lineage["options"]
    if lineage["draft_checkpoint_sha256"] != parent_sha256:
        raise ValueError("The reported checkpoint has different starting weights.")
    if image_cache_sha256 is not None and options.get("reference_prefill_cache_sha256") != image_cache_sha256:
        raise ValueError("The reported image cache does not match the configured committed cache.")
    if not (
        summary["stopped_at"] == steps and options["steps"] == steps and summary["stop_reason"] == "steps"
        and summary["checkpoint_policy"] == "weights_only"
        and summary["target_device"] == summary["draft_device"] == "cuda:0"
        and options.get("reference_source") == "mixed_image_video"
        and options.get("video_mix_ratio") == RATIO and options.get("objective") == "reference_ce"
        and options.get("reference_kl_weight") == 0.3
    ):
        raise ValueError("The stage is not a completed weights-only mixed continuation on CUDA.")
    rows = read_jsonl(directory / "train_log.jsonl")
    if [row["step"] for row in rows] != list(range(1, steps + 1)):
        raise ValueError("The journal must contain all ordered optimizer updates.")
    times, peaks, rates = [], [], []
    modality_loss = {"image": [], "video": []}
    for row in rows:
        times.append(number(row["wall_seconds"], "step time", positive=True))
        peaks.append(number(row["peak_allocated_bytes"], "peak allocated bytes", positive=True))
        number(row["grad_norm"], "gradient norm")
        rates.append(number(row["lr"], "learning rate", positive=True))
        expected = "video" if row["step"] % 2 == 0 else "image"
        batches = row["micro_batches"]
        if not batches or any(batch["reference_modality"] != expected for batch in batches):
            raise ValueError("The journal does not contain the expected interleaved modalities.")
        modality_loss[expected].append(statistics.fmean(number(batch["loss"], "loss") for batch in batches))
    modality_updates = {kind: len(losses) for kind, losses in modality_loss.items()}
    if modality_updates != summary["updates_by_modality"] or min(modality_updates.values()) < 1:
        raise ValueError("The journal and summary disagree on mixed update counts.")
    if max(peaks) > max_peak_bytes:
        raise ValueError("The stage exceeded the peak CUDA allocation gate.")
    if max(times) > max_step_seconds:
        raise ValueError("The stage exceeded the optimizer step time limit.")
    if expected_max_lr is not None:
        config = load_json(run / "config.json")
        configured_lr = config["train"]["lr"]
        # The CLI keeps scientific-notation overrides as strings in the run JSON.
        if isinstance(configured_lr, str):
            configured_lr = float(configured_lr)
        if not (configured_lr == expected_max_lr and math.isclose(max(rates), expected_max_lr)
                and rates[-1] < max(rates)):
            raise ValueError("The full continuation did not record the expected decayed learning rate.")
    return {
        "updates": steps, "updates_by_modality": modality_updates, "max_step_seconds": max(times),
        "median_step_seconds": statistics.median(times), "completed_update_wall_seconds": sum(times),
        "learning_rate": {"first": rates[0], "peak": max(rates), "last": rates[-1]},
        "peak_allocated_bytes": max(peaks), "checkpoint": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size, "checkpoint_sha256": sha256_file(checkpoint),
        "loss_by_modality": {kind: {"first": losses[0], "last": losses[-1], "mean": statistics.fmean(losses)}
                             for kind, losses in modality_loss.items()},
    }


def image_rows(heldout, count, *, seed=42):
    selected = []
    for name in IMAGE_PANELS:
        directory = heldout / name / "data"
        rows = read_jsonl(directory / "val.jsonl")
        rows.sort(key=lambda row: hashlib.sha256(f"{seed}/{name}/{row['id']}".encode()).digest())
        used = set()
        for row in rows:
            if len(row["images"]) != 1:
                continue
            source = Path(row["images"][0])
            if source.is_absolute() or ".." in source.parts:
                raise ValueError(f"Invalid media path in {name}.")
            image = directory / "media" / source
            turns = row["conversations"]
            if len(turns) < 1 or turns[0].get("from") != "human" or not turns[0]["value"].replace("<image>", "").strip():
                raise ValueError(f"Missing held-out prompt for {row['id']}.")
            if not image.is_file():
                raise FileNotFoundError(image)
            if source in used:
                continue
            used.add(source)
            selected.append({"id": f"{name}/{row['id']}", "images": [str(image.resolve())],
                             "conversations": [turns[0]]})
            if len(used) == count:
                break
        if len(used) != count:
            raise ValueError(f"Insufficient distinct held-out images for {name}.")
    return selected


def acceptance_rows(path, *, expected_count, expected_visual_tokens=None):
    report = load_json(path)
    if report.get("status") != "complete" or len(report.get("cases", [])) != 1:
        raise ValueError(f"Incomplete native AL audit: {path}")
    case = report["cases"][0]
    if len(case["requests"]) != expected_count or case["summary"]["completed"] != expected_count:
        raise ValueError(f"Unpaired native AL requests: {path}")
    rows = {}
    for row in case["requests"]:
        name = row["session_id"]
        if row["status"] != "completed" or name in rows:
            raise ValueError(f"Invalid native AL request: {name}")
        if expected_visual_tokens is not None and (
            row.get("video_geometry_matches") is not True
            or row.get("native_video", {}).get("video_tokens") != expected_visual_tokens
        ):
            raise ValueError(f"Expected {expected_visual_tokens} actual visual tokens for {name}.")
        meta = row["native_meta"]
        rounds = meta.get("spec_verify_ct", 0)
        accepted = meta.get("spec_num_correct_drafts", 0)
        proposed = meta.get("spec_num_proposed_drafts", 0)
        if any(type(value) is not int or value < 0 for value in (rounds, accepted, proposed)) or accepted > proposed:
            raise ValueError(f"Invalid speculative counters: {name}")
        if rounds == 0 and (accepted or proposed or len(row["tokens"]) > 1):
            raise ValueError(f"Missing native speculative accounting: {name}")
        rows[name] = {"rounds": rounds, "accepted": accepted, "proposed": proposed,
                      "emitted": len(row["tokens"]), "tokens": row["tokens"]}
    return report, rows


def pair_acceptance(before_path, after_path, *, expected_count, selected_panels, expected_visual_tokens=None):
    before, base = acceptance_rows(before_path, expected_count=expected_count, expected_visual_tokens=expected_visual_tokens)
    after, updated = acceptance_rows(after_path, expected_count=expected_count, expected_visual_tokens=expected_visual_tokens)
    media_key = "video_assets" if selected_panels == ("video",) else "session_images"
    for key in ("source_sha256", "target_config_sha256", "target_processor_files_sha256",
                "session_prompts_sha256", "sampling", "engine_options_sha256", media_key):
        if key not in before or before[key] != after.get(key):
            raise ValueError(f"Unpaired AL audit configuration field: {key}")
    if base.keys() != updated.keys():
        raise ValueError("Unpaired AL audit session IDs.")
    groups = {key: [] for key in selected_panels}
    if expected_visual_tokens is not None:
        if set(base) != {f"{clip}-description" for clip in VIDEO_IDS}:
            raise ValueError("The paired video AL audit requires both exact held-out clip IDs.")
        groups.update({clip: [f"{clip}-description"] for clip in VIDEO_IDS})
    for name in base:
        kind = "video" if selected_panels == ("video",) else name.partition("/")[0]
        groups[kind].append(name)

    def totals(rows, names):
        rounds = sum(rows[name]["rounds"] for name in names)
        accepted = sum(rows[name]["accepted"] for name in names)
        emitted_with_verify = sum(rows[name]["emitted"] for name in names if rows[name]["rounds"] > 0)
        return {
            "rounds": rounds, "accepted": accepted, "emitted": sum(rows[name]["emitted"] for name in names),
            "zero_verify_requests": sum(rows[name]["rounds"] == 0 for name in names),
            "native_al": emitted_with_verify / rounds if rounds else None,
            "accepted_per_verify_round": accepted / rounds if rounds else None,
        }

    result = {}
    for panel, names in groups.items():
        if not names:
            raise ValueError(f"Missing AL panel {panel}.")
        a, b = totals(base, names), totals(updated, names)
        result[panel] = {
            "requests": len(names), "starting": a, "unified": b,
            "token_exact_pairs": sum(base[name]["tokens"] == updated[name]["tokens"] for name in names),
            "delta_native_al": (b["native_al"] - a["native_al"]
                                if a["native_al"] is not None and b["native_al"] is not None else None),
        }
    return result


@dataclass(frozen=True)
class Assets:
    ssd: Path
    experiment: Path
    video_panel: Path

    @property
    def target(self):
        return self.ssd / "target8b"

    @property
    def train_python(self):
        return self.ssd / "venv/bin/python"

    @property
    def sglang_python(self):
        return self.experiment / "g1-sglang-0523/venv/bin/python"

    @property
    def formal(self):
        return self.experiment / "formal-g0/distilled_cross_head"

    @property
    def checkpoint(self):
        return self.formal / "train/ckpt_final.pt"

    @property
    def reference_cache(self):
        return self.experiment / "formal-g0-reference-cache"

    @property
    def images(self):
        return self.ssd / "heldout"

    @property
    def videos(self):
        return self.experiment / "g1-cooldown-video-1201/videos"

    @property
    def annotations(self):
        return self.experiment / "g1-videomme/annotations.parquet"

    @property
    def baseline_export(self):
        return self.experiment / "g1-adapted-followup/pavb-draft"

    def preflight(self):
        required = [self.target / "config.json", self.train_python, self.sglang_python,
                    self.formal / "config.json", self.checkpoint, self.video_panel,
                    self.reference_cache / "manifest.json", self.annotations,
                    self.baseline_export / "bridge.json", self.baseline_export / "model.safetensors",
                    self.ssd / "prepared/train/regen/target_data.jsonl"]
        required.extend(self.videos / f"{clip}.mp4" for clip in VIDEO_IDS)
        for path in required:
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)


def train_command(assets, run, steps):
    return [assets.train_python, "-m", "vlm_dflash", "train-opd", "--config", assets.formal / "config.json",
            "--checkpoint", assets.checkpoint, "--run-dir", run, "--steps", steps, "--save-weights-only",
            "--link-initial-checkpoint", "--dataset-run", assets.ssd / "prepared/train", "--video-panel",
            assets.video_panel, "--video-mix-ratio", RATIO, "--reference-prefill-cache", assets.reference_cache,
            "--reference-cache-final-hidden", "--reference-cache-compact-topk", "--visual-selection", "topk_attn",
            "--borrowed-anchor-execution", "packed", "--borrowed-visual-layers", "24", "28", "33",
            "--visual-route-layers", "24", "28", "33", "--borrowed-visual-budget", "128", "--objective",
            "reference_ce", "--reference-kl-weight", "0.3", "--teacher-hidden-capture", "selected",
            "--teacher-mlp-chunk-rows", "512", "--video-rope-chunk-rows", "1024", "--set", "target.device=cuda:0",
            "--set", "train.device=cuda:0", "--set", "drafter.attention_backend=sdpa", "--set",
            "train.grad_accumulation_steps=2", "--anchors", "8", "--set", "train.lr=3e-5"]


def validate_baseline(assets, evidence_path):
    evidence = load_json(evidence_path)["pavb"]
    checkpoint_digest = sha256_file(assets.checkpoint)
    export_digest = sha256_file(assets.baseline_export / "model.safetensors")
    if not (
        Path(evidence["checkpoint"]).resolve() == assets.checkpoint.resolve()
        and Path(evidence["export"]).resolve() == assets.baseline_export.resolve()
        and evidence["checkpoint_sha256"] == checkpoint_digest
        and evidence["export_weight_sha256"] == export_digest
        and evidence["export_tensors"] == evidence["equal_tensors"] > 0
        and not any(evidence[field] for field in ("unequal_tensors", "checkpoint_only_keys", "export_only_keys"))
        and load_json(assets.baseline_export / "bridge.json")["weights_sha256"] == export_digest
    ):
        raise ValueError("The starting native export failed the formal checkpoint tensor audit.")
    return {"checkpoint_sha256": checkpoint_digest, "native_weights_sha256": export_digest,
            "tensor_matched": evidence["equal_tensors"], "audit_source": str(evidence_path)}


def audit_command(assets, output, draft, image_manifest, image_count, panel, options, *, video_tokens=16384):
    inputs = ["--source", image_manifest, "--images-dir", assets.images, "--limit", image_count,
              "--requests", image_count, "--max-model-len", "4096"]
    if panel == "video":
        if video_tokens not in VIDEO_AUDIT_TOKENS:
            raise ValueError("The paired video AL audit uses exact 16K and 32K shapes.")
        inputs = ["--video-mme", assets.annotations, "--videos-dir", assets.videos, "--video-id", VIDEO_IDS[0],
                  "--video-id", VIDEO_IDS[1], "--video-description", "--video-decoder", "decord",
                  "--video-frames", video_tokens // 64, "--video-height", "256", "--video-width", "512",
                  "--video-resize-alignment-32", "--requests", len(VIDEO_IDS),
                  "--max-model-len", 20480 if video_tokens == 16384 else 40960]
    return [assets.sglang_python, REPO / "scripts/benchmark_native_visual_sglang.py", "--target", assets.target,
            "--output", output, "--draft", draft, "--arm", "borrowed", "--speculative-tokens", "7",
            "--visual-route", "page-summary:32:33:64:8:0.8:cooldown", "--engine-options", options,
            "--new-tokens", "128", "--warmup", "0", "--repeats", "1", "--concurrency", "1",
            "--max-num-seqs", "1", "--gpu-memory-utilization", "0.72", "--timeout", "300", *inputs]


def free_bytes(path):
    state = os.statvfs(path)
    return state.f_bavail * state.f_frsize


def check_disk(work, *, reserve=0, exporting=False):
    floor = max(DISK_FLOOR, EXPORT_FLOOR if exporting else 0)
    available = {"/": free_bytes(Path("/")), "/home": free_bytes(Path("/home")), str(work): free_bytes(work)}
    if any(value <= floor for value in available.values()) or available[str(work)] <= floor + reserve:
        raise RuntimeError(f"Disk guard requires >{floor} bytes on both mounts and >{floor + reserve} "
                           f"bytes in the output filesystem. Observed {available}.")
    return available


def nvidia(gpu, *args):
    return subprocess.check_output(["nvidia-smi", "-i", gpu, *args,
                                    "--format=csv,noheader,nounits"], text=True, timeout=10).strip()


def idle_gpu(gpu):
    residents = nvidia(gpu, "--query-compute-apps=pid")
    used = int(nvidia(gpu, "--query-gpu=memory.used"))
    if any(row.strip().isdecimal() for row in residents.splitlines()) or used >= 500:
        raise RuntimeError(f"GPU {gpu} is occupied (used MiB: {used}).")


def runtime_environment(assets):
    environment = {
        **os.environ, "PYTHONPATH": str(REPO), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    cuda = assets.ssd / "g1-cuda-components-13.0/nvidia/cu13"
    if cuda.is_dir():
        environment["CUDA_HOME"] = str(cuda)
        environment["PATH"] = str(cuda / "bin") + ":" + environment.get("PATH", "")
        environment["LD_LIBRARY_PATH"] = str(cuda / "lib") + ":" + environment.get("LD_LIBRARY_PATH", "")
    kernel_cache = assets.ssd / "g1-native/triton"
    if kernel_cache.is_dir():
        environment["TRITON_CACHE_DIR"] = str(kernel_cache)
    # Audit the draft under one fixed native verify policy.
    for key in list(environment):
        if key.startswith(("VELA_SGLANG_", "VELA_PHASE", "VELA_SHARED_VISUAL_KV_")):
            del environment[key]
    return environment


def terminate(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run_stage(command, *, name, work, environment, gpu, uses_gpu=True, reserve=0, exporting=False):
    check_disk(work, reserve=reserve, exporting=exporting)
    if uses_gpu:
        idle_gpu(gpu)
    arguments = list(map(str, command))
    write_json(work / f"{name}.command.json", arguments)
    peak_mib = None
    with (work / f"{name}.log").open("a") as log:
        child = subprocess.Popen(arguments, cwd=REPO, env=environment, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                check_disk(work, exporting=exporting)
                if uses_gpu:
                    used = int(nvidia(gpu, "--query-gpu=memory.used"))
                    peak_mib = max(used, peak_mib or 0)
                try:
                    child.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            terminate(child)
            raise
    write_json(work / f"{name}.exit.json", {"returncode": child.returncode, "gpu_peak_used_mib": peak_mib})
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode, arguments)


def require_same_export_device(work, export):
    parent = export.parent
    while not parent.exists():
        parent = parent.parent
    if work.stat().st_dev != parent.stat().st_dev:
        raise ValueError("The native and portable export paths must share one filesystem for the weight hardlink.")


def make_training(run, *, steps, smoke, assets, work, environment, gpu, args, base_digest, cache_digest,
                  continuation=False):
    summary = run / "train/train_summary.json"
    if not summary.is_file():
        if smoke:
            raise FileNotFoundError(f"Expected a completed smoke at {run}.")
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f"An incomplete weights-only stage remains at {run}. The launcher preserves it.")
        run_stage(train_command(assets, run, steps), name=f"opd-{steps}", work=work, environment=environment,
                  gpu=gpu, reserve=assets.checkpoint.stat().st_size + WRITE_MARGIN)
    return validate_training(run, steps=steps, parent_sha256=base_digest,
                             max_peak_bytes=int(args.max_vram_gib * 2**30),
                             max_step_seconds=args.max_step_seconds, image_cache_sha256=cache_digest,
                             expected_max_lr=3e-5 if continuation else None)


def publish_export(export, *, train_run, verified, assets, work, environment, gpu):
    from vlm_dflash.export.sglang_bridge import export_sglang_draft

    portable = work / "portable"
    hf_receipt = work / "portable.receipt.json"
    native_receipt = work / "native.receipt.json"
    checkpoint_digest = verified["checkpoint_sha256"]
    hf_path = portable / "model.safetensors"
    if portable.exists():
        hs = load_json(hf_receipt)
        if hs != {"checkpoint_sha256": checkpoint_digest, "weights_sha256": sha256_file(hf_path)}:
            raise ValueError("Existing portable export does not match the verified training stage.")
    else:
        run_stage([assets.train_python, "-m", "vlm_dflash", "export", train_run, "--out-dir", portable],
                  name="portable-export", work=work, environment=environment, gpu=gpu, uses_gpu=False,
                  reserve=verified["checkpoint_bytes"] + WRITE_MARGIN, exporting=True)
        hs = {"checkpoint_sha256": checkpoint_digest, "weights_sha256": sha256_file(hf_path)}
        write_json(hf_receipt, hs)
    check_disk(work, reserve=WRITE_MARGIN, exporting=True)
    if export.exists():
        evidence = load_json(native_receipt)
        if evidence["training_checkpoint_sha256"] != checkpoint_digest:
            raise ValueError("Existing native export belongs to another training checkpoint.")
        bridge = load_json(export / "bridge.json")
        if evidence["bridge"] != bridge:
            raise ValueError("Existing native export receipt differs from bridge metadata.")
    else:
        bridge = export_sglang_draft(portable, export, target_path=assets.target,
                                     visual_layer_ids=(24, 28, 33), link_weights=True)
        write_json(native_receipt, {"training_checkpoint_sha256": checkpoint_digest, "bridge": bridge})
    weights = export / "model.safetensors"
    if (not weights.samefile(hf_path) or sha256_file(weights) != hs["weights_sha256"]
            or bridge["weights_sha256"] != hs["weights_sha256"]):
        raise ValueError("The native export does not share the verified portable weight inode.")
    check_disk(work, exporting=True)
    return {"export_dir": str(export), "portable_dir": str(portable),
            "weights_sha256": bridge["weights_sha256"], "weight_bytes": weights.stat().st_size,
            "same_weight_inode": True}


def run_acceptance(assets, export, *, work, environment, gpu, images_per_panel):
    items = image_rows(assets.images, images_per_panel)
    sources = work / "heldout-images.jsonl"
    rendered = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in items)
    if sources.exists() and sources.read_text() != rendered:
        raise ValueError("Existing held-out panel has a different workload identity.")
    sources.write_text(rendered)
    options = work / "al-native-options.json"
    write_json(options, {"attention_backend": "triton", "page_size": 16, "sampling_backend": "pytorch"})
    runs = {}
    panels = [("images", None), *(("video", visual) for visual in VIDEO_AUDIT_TOKENS)]
    digests = {alias: sha256_file(draft / "model.safetensors")
               for alias, draft in (("starting", assets.baseline_export), ("unified", export))}
    for panel, visual in panels:
        label = panel if visual is None else f"video-{visual}"
        for alias, draft in (("starting", assets.baseline_export), ("unified", export)):
            output = work / f"al-{label}-{alias}.json"
            if not output.is_file():
                geometry = {"video_tokens": visual} if visual is not None else {}
                run_stage(audit_command(assets, output, draft, sources, len(items), panel, options, **geometry),
                          name=f"al-{label}-{alias}", work=work, environment=environment, gpu=gpu)
            observed = load_json(output)
            if observed.get("draft_checkpoint_sha256") != digests[alias]:
                raise ValueError("AL report model identity differs from the requested export.")
            runs[label, alias] = output
    result = {
        "definition": "Native AL is emitted tokens divided by verify rounds, excluding zero-verify requests.",
        "sampling": "Greedy natural EOS, fixed K=7. Output parity is recorded separately.",
        "heldout_image_manifest_sha256": sha256_file(sources),
        "images": pair_acceptance(runs["images", "starting"], runs["images", "unified"],
                                  expected_count=len(items), selected_panels=IMAGE_PANELS),
        "video": {
            str(visual): pair_acceptance(runs[f"video-{visual}", "starting"], runs[f"video-{visual}", "unified"],
                                         expected_count=len(VIDEO_IDS), selected_panels=("video",),
                                         expected_visual_tokens=visual)
            for visual in VIDEO_AUDIT_TOKENS
        },
    }
    write_json(work / "paired_al.json", result)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, default=RUN_ROOT / "exports/pavb_unified_v3")
    parser.add_argument("--smoke-run", type=Path, help="Validate a completed mixed smoke from the upstream GPU gate.")
    stop_after = parser.add_mutually_exclusive_group()
    stop_after.add_argument("--smoke-only", action="store_true",
                            help="Validate the 20-update smoke and return its timing.")
    stop_after.add_argument("--export-only", action="store_true",
                            help="Stop after verified export so a dedicated live gate can run before paired AL.")
    parser.add_argument("--asset-root", type=Path, default=ASSETS)
    parser.add_argument("--experiment-root", type=Path, default=EXPERIMENT)
    parser.add_argument("--video-panel", type=Path, default=RUN_ROOT / "longvale-committed-panel.jsonl")
    parser.add_argument("--baseline-audit", type=Path, default=RUN_ROOT / "checkpoints.json")
    parser.add_argument("--images-per-panel", type=int, default=8)
    parser.add_argument("--max-vram-gib", type=float, default=47.5)
    parser.add_argument("--max-step-seconds", type=float, default=300)
    parser.add_argument("--preflight", action="store_true", help="Audit the asset paths and disk budget on CPU.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    assets = Assets(args.asset_root.resolve(), args.experiment_root.resolve(), args.video_panel.resolve())
    assets.preflight()
    if args.images_per_panel < 1:
        raise ValueError("The AL audit requires images in every held-out panel.")
    number(args.max_vram_gib, "maximum VRAM", positive=True)
    number(args.max_step_seconds, "maximum step time", positive=True)
    work, export = args.work_dir.resolve(), args.export_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if not args.smoke_only:
        require_same_export_device(work, export)
    checkpoint_bytes = assets.checkpoint.stat().st_size
    new_weights = int(args.smoke_run is None) + (0 if args.smoke_only else 2)
    reserve = new_weights * checkpoint_bytes + WRITE_MARGIN
    starting = validate_baseline(assets, args.baseline_audit)
    if args.preflight:
        items = image_rows(assets.images, args.images_per_panel)
        print(json.dumps({"free_bytes": check_disk(work, reserve=reserve),
                          "weights_bytes": checkpoint_bytes, "conservative_new_write_reserve": reserve,
                          "starting_export": starting, "image_sessions": len(items),
                          "video_ids": list(VIDEO_IDS)}, indent=2))
        return

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not gpu or "," in gpu:
        raise ValueError("Lease exactly one physical GPU via CUDA_VISIBLE_DEVICES.")
    environment = runtime_environment(assets)
    with (work / "phase5.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = work / "phase5_status.json"
        record = {"status": "running", "gpu": gpu, "source_checkpoint": str(assets.checkpoint),
                  "starting_native_export": starting}
        write_json(status, record)
        try:
            base_digest = starting["checkpoint_sha256"]
            cache_digest = sha256_file(assets.reference_cache / "manifest.json")
            existing_smoke = args.smoke_run is not None
            smoke = args.smoke_run.resolve() if existing_smoke else work / "mixed_smoke"
            record["smoke"] = make_training(smoke, steps=SMOKE_UPDATES, smoke=existing_smoke, assets=assets,
                                           work=work, environment=environment, gpu=gpu, args=args,
                                           base_digest=base_digest, cache_digest=cache_digest)
            if args.smoke_only:
                record["status"] = "smoke_complete"
                record["projected_500_update_seconds"] = (
                    record["smoke"]["completed_update_wall_seconds"] / SMOKE_UPDATES * FULL_UPDATES
                )
                write_json(status, record)
                return
            plan = training_plan(record["smoke"])
            plan_file = work / "training-plan.json"
            if plan_file.exists() and load_json(plan_file) != plan:
                raise ValueError("The smoke disagrees with the previously committed training plan.")
            write_json(plan_file, plan)
            record["training_plan"] = plan
            record["projected_500_update_seconds"] = plan["projected_500_update_seconds"]
            write_json(status, record)
            updates = plan["selected_updates"]
            full = work / f"mixed_{updates}"
            record["training"] = make_training(full, steps=updates, smoke=False, assets=assets,
                                              work=work, environment=environment, gpu=gpu, args=args,
                                              base_digest=base_digest, cache_digest=cache_digest, continuation=True)
            write_json(status, record)
            if sha256_file(assets.checkpoint) != base_digest:
                raise ValueError("The formal source checkpoint changed during Phase 5.")
            record["export"] = publish_export(export, train_run=full, verified=record["training"], assets=assets,
                                              work=work, environment=environment, gpu=gpu)
            if args.export_only:
                record["status"] = "export_complete"
                write_json(status, record)
                return
            write_json(status, record)
            record["paired_al"] = run_acceptance(assets, export, work=work, environment=environment, gpu=gpu,
                                                 images_per_panel=args.images_per_panel)
            record["status"] = "complete"
            write_json(status, record)
        except BaseException as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(status, record)
            raise


if __name__ == "__main__":
    def stop(signum, _frame):
        raise KeyboardInterrupt(f"Phase 5 launcher interrupted by signal {signum}.")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    main()
