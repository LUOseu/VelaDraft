"""Deterministic, CPU-only workload definitions and held-out asset admission."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

SSD_DEFAULT = Path("/tmp/vela-g0-ssd-20261130.q9cdF7")
CAMPAIGN_DEFAULT = Path("/home/lyh/vela-g0-scale-20261130")
AR = ("triton-ar", "flashinfer-ar", "vllm-ar")
VELA = ("vela-triton", "vela-flashinfer")
ABLATIONS = ("vela-no-verify", "vela-no-route", "vela-no-schedule", "vela-no-text-prefill")
TABLE_ARMS = {
    1: (*AR, "projected", VELA[0]),
    2: (*AR, "projected", *VELA),
    3: (AR[0], AR[2], VELA[0], "vela-static"),
    4: (AR[0], "projected", VELA[0], *ABLATIONS),
}
VIDEO_IDS = ("316", "555", "403", "516")
RADIX_IDS = VIDEO_IDS[:2]
IMAGE_PROMPTS = {
    "allava": "Use the image to answer the question in about 90–110 words. Start with your conclusion, "
              "then explain the observations that support it. Mention specific details you can see.\nQuestion: ",
    "chartqa": "Analyze this chart in about 90–110 words. State the answer, identify the relevant axes, "
               "series or labels, and explain how you read or calculated the result. Use only visible data.\nQuestion: ",
    "ocrbench": "Describe and analyze this image in about 90–110 words. First answer the question, "
                "then discuss the visible text, its layout, and how visual details support your reading. "
                "Mention uncertainty where the image is ambiguous.\nQuestion: ",
}
BRIEF_DIRECTIVE = re.compile(
    r"\s*(?:answer|respond to) the (?:question|prompt) using (?:a |only )?"
    r"(?:single |one )?(?:word|phrase)(?: or (?:a )?(?:word|phrase))?[.\s]*$",
    re.I,
)
VIDEO_PROMPT = (
    "Describe this video in about 110–150 words. Give a grounded account of the main activity, "
    "then describe the setting, people or objects, and changes from the beginning through the end. "
    "Use concrete details from the footage and keep uncertain details qualified."
)
FINAL_FOLLOWUP = (
    "What visual evidence best supports your description of how this clip ends? "
    "Answer briefly and cite one concrete detail from the final part of the video."
)
QA_PREFIX = "Choose the best option based on the video. Start with the option letter and explain briefly."


@dataclass(frozen=True)
class Case:
    id: str
    table: int
    modality: str
    scenario: str
    concurrency: int
    requests: int
    max_new_tokens: int
    visual_tokens: int | None = None
    clip_ids: tuple[str, ...] = ()
    turn: int | None = None
    aperture: str | None = None

    def to_dict(self):
        result = asdict(self)
        result["clip_ids"] = list(result["clip_ids"])
        return result

    @property
    def frames(self):
        return self.visual_tokens // 64 if self.visual_tokens is not None else None


def table_cases(table, arm, *, image_count=96):
    if table not in TABLE_ARMS or arm not in TABLE_ARMS[table]:
        raise ValueError(f"{arm} is outside the Table {table} comparison matrix.")
    if table == 1:
        if not 64 <= image_count <= 128:
            raise ValueError("The image panel needs 64–128 distinct images.")
        return [Case(f"image-c{c}", table, "image", "long_response", c, image_count, 128)
                for c in (1, 4, 8, 16, 32, 64)]
    if table == 2:
        shapes = [(16384, 1), (32768, 1), (16384, 2), (16384, 4)]
        if arm != "vllm-ar":
            shapes.insert(2, (65536, 1))
        return [Case(f"video-{v}-c{c}", table, "video", "description", c, len(VIDEO_IDS), 192, v, VIDEO_IDS)
                for v, c in shapes]
    if table == 3:
        return [
            Case(f"radix-{v}-{clip}-{label}", table, "video", scenario, c, c, 40, v, (clip,), turn)
            for v in (16384, 32768)
            for clip in RADIX_IDS
            for label, scenario, c, turn in (
                *((f"turn{turn}", "dialogue", 1, turn) for turn in range(1, 5)), ("burst", "warm_burst", 4, None)
            )
        ]
    ablation = arm.removeprefix("vela-no-") if arm in ABLATIONS else None
    return [Case(f"capacity-{v}-c{c}", table, "video", "capacity", c, 24, 128, v, VIDEO_IDS, aperture=ablation)
            for v in (8192, 16384) for c in (4, 8, 12)]


def manifest(image_count=96):
    return {
        "format": "velaserve-suite-manifest-v1",
        "runs": [{"table": t, "arm": a, "workloads": [case.to_dict() for case in table_cases(t, a, image_count=image_count)]}
                 for t, arms in TABLE_ARMS.items() for a in arms],
        "exclusions": [{"table": 2, "arm": "vllm-ar", "visual_tokens": 65536,
                        "reason": "The requested vLLM video control covers 16K and 32K."}],
        "image_count": image_count,
    }


def stable_order(rows, seed):
    return sorted(rows, key=lambda row: (hashlib.sha256(f"{seed}\x1f{row['id']}".encode()).digest(), row["id"]))


def rows_jsonl(path):
    with path.open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def image_prompt(dataset, question):
    question = BRIEF_DIRECTIVE.sub("", question.replace("<image>", "")).strip()
    if not question:
        raise ValueError("Long-form image prompting requires a nonempty source question.")
    return IMAGE_PROMPTS[dataset] + question


def image_assets(heldout, *, count=96, seed=42):
    """Select disjoint content hashes and retain both actual resolution and prompt provenance."""
    from PIL import Image
    from vlm_dflash.eval.native import digest

    table_cases(1, "triton-ar", image_count=count)
    quotas = {"allava": count - 2 * (count // 4), "chartqa": count // 4, "ocrbench": count // 4}
    picked = []
    seen = set()
    for dataset in quotas:
        source = heldout / dataset / "data" / "val.jsonl"
        rows = list(rows_jsonl(source))
        candidates = []
        for row in stable_order(rows, seed):
            if len(row["images"]) != 1:
                continue
            media_dir = source.parent / "media"
            media = (media_dir / row["images"][0]).resolve()
            # Dataset metadata is trusted only within the actual media directory.
            if not media.is_relative_to(media_dir.resolve()):
                raise ValueError(f"Invalid held-out image path in {source}.")
            if not media.is_file():
                raise FileNotFoundError(media)
            question = next(turn["value"] for turn in row["conversations"] if turn["from"] == "human")
            with Image.open(media) as image:
                width, height = image.size
            candidates.append((width * height, row, media, width, height, question))

        # Use the high-resolution half before admitting smaller source images.
        # Stable sorting preserves seed order within a resolution tier.
        median_pixels = sorted(candidate[0] for candidate in candidates)[len(candidates) // 2] if candidates else 0
        candidates.sort(key=lambda candidate: candidate[0] < median_pixels)
        admitted = 0
        for _, row, media, width, height, question in candidates:
            media_hash = digest(media)
            if media_hash in seen:
                continue
            seen.add(media_hash)
            prompt = image_prompt(dataset, question)
            picked.append({
                "id": f"{dataset}:{row['id']}", "dataset": dataset, "media": str(media),
                "media_sha256": media_hash, "source": str(source), "width": width, "height": height,
                "question": prompt, "question_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            })
            admitted += 1
            if admitted >= quotas[dataset]:
                break
        if admitted != quotas[dataset]:
            raise ValueError(f"Could not admit {quotas[dataset]} distinct held-out {dataset} images.")
    return stable_order(picked, seed)


def video_assets(annotations, directory, table):
    from vlm_dflash.eval.video_mme import load_video_mme

    clips = RADIX_IDS if table == 3 else VIDEO_IDS
    grouped = {clip: [] for clip in clips}
    for row in load_video_mme(annotations, directory, list(clips)):
        grouped[row["video_id"]].append(row)
    return grouped


def qa_turns(rows):
    if len(rows) < 3:
        raise ValueError("The shared-prefix test needs three distinct official questions per clip.")
    official = [
        {"question": "\n".join((QA_PREFIX, row["question"], *row["options"])),
         "answer": row["answer"], "annotation_id": row["id"]}
        for row in rows[:3]
    ]
    questions = [item["question"] for item in official]
    if len(set(questions)) != 3:
        raise ValueError("The Video-MME dialogue questions must be distinct.")
    return [*official, {"question": FINAL_FOLLOWUP, "answer": None, "annotation_id": None}]


def messages(kind, turns, history=()):
    if kind not in ("image", "video") or not turns or len(history) != len(turns) - 1:
        raise ValueError("A multimodal prompt needs one initial medium and aligned prior assistant history.")
    output = []
    for index, question in enumerate(turns):
        content = ([{"type": kind}] if index == 0 else []) + [{"type": "text", "text": question}]
        output.append({"role": "user", "content": content})
        if index < len(history):
            output.append({"role": "assistant", "content": [{"type": "text", "text": history[index]}]})
    return output
