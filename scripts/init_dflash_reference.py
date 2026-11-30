#!/usr/bin/env python3
"""Write one randomly initialized DFlash checkpoint for paired training arms."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.provenance import identity_from_contract


def initialize(config, output, *, seed, overrides=()):
    config, output = Path(config), Path(output)
    if output.exists():
        raise FileExistsError(output)
    cfg = apply_overrides(load_config(config), overrides)
    algorithm = get_algorithm(cfg.get("algorithm"))
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    if algorithm.name != "dflash" or contract["target"]["model_type"] != "qwen3_vl":
        raise ValueError("This random reference initializer requires Qwen3-VL with plain DFlash.")
    dtype_name = (cfg.get("train") or {}).get("draft_dtype", "bfloat16")
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype_name)
    if dtype is None:
        raise ValueError(f"Unsupported draft dtype {dtype_name!r}.")
    draft_config = algorithm.build_draft_config(contract, cfg)
    metadata = algorithm.checkpoint_metadata(contract, cfg, draft_config)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        draft = algorithm.build_inference_module(metadata["draft_config"], metadata["attention_backend"]).to(dtype=dtype)
    checkpoint = {
        **metadata, "format": "vlm-dflash-ckpt-v1", "algorithm": "dflash", "step": 0,
        "identity": identity_from_contract(contract), "model": draft.state_dict(),
        "head": "tied_embedding" if contract["head"]["tie_word_embeddings"] else "target_lm_head",
        "initialization": {"mode": "random", "seed": seed},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".dflash-init-") as temporary:
        torch.save(checkpoint, temporary)
        temporary.flush()
        os.link(temporary.name, output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    initialize(args.config, args.output, seed=args.seed, overrides=args.set)
