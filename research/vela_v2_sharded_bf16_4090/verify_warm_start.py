"""Exercise BF16 warm-start export and reload on the repository's tiny capture fixture."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_multifidelity_control import _fixture, disk_control
from vlm_dflash.dflash.factory import load_checkpoint


def main():
    with TemporaryDirectory(prefix="vela-bf16-weights-") as temporary:
        paths, _ = disk_control.__wrapped__(Path(temporary))
        checkpoint = torch.load(paths.checkpoint, weights_only=False)
        checkpoint.update(format="vlm-dflash-ckpt-v1", attention_backend="sdpa",
                          draft_config=_fixture()[0].draft_model.config.to_dict())
        torch.save(checkpoint, paths.checkpoint)
        subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1",
             "--nproc-per-node", "1", "scripts/train_visual_sharded.py", "--backend", "gloo",
             "--steps", "2", "--anchors", "3", "--draft-dtype", "bfloat16", "--features", str(paths.features),
             "--checkpoint", str(paths.checkpoint), "--contract", str(paths.contract), "--out", str(paths.out)],
            cwd=ROOT, check=True,
        )
        draft, saved = load_checkpoint(paths.out / "ckpt_final.pt")
        if (saved["draft_dtype"], saved["weights_dtype"], saved["step"]) != ("bfloat16", "float32", 2):
            raise ValueError("The saved warm-start checkpoint lost its compute or master-weight metadata.")
        written = [saved["model"][name] for name, _ in draft.named_parameters()]
        if any(value.dtype != torch.float32 for value in written):
            raise ValueError("The warm-start output did not preserve FP32 trainable weights.")
        count = sum((value != value.bfloat16().float()).count_nonzero().item() for value in written)
        if not count:
            raise ValueError("Reload did not recover any values outside BF16 precision.")
        print(json.dumps({"steps": saved["step"], "weights_dtype": "float32", "sub_bf16_values": count}))


if __name__ == "__main__":
    main()
