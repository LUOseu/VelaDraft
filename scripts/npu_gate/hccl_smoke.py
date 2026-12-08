"""HCCL collective smoke + bandwidth probe. Launch with torch.distributed.run."""

import json
import os
import time

import torch
import torch_npu  # noqa: F401
import torch.distributed as dist


def timed(operation, iterations=20, warmup=5):
    stream = torch.npu.current_stream()
    for _ in range(warmup):
        operation()
    stream.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        operation()
    stream.synchronize()
    return (time.perf_counter() - start) / iterations


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    dist.init_process_group("hccl")
    device = torch.device(f"npu:{local}")
    result = {"world_size": world, "backend": dist.get_backend(), "device": torch.npu.get_device_name(local)}

    small = torch.full((1,), float(rank + 1), device=device)
    gathered = torch.zeros(world, device=device)
    dist.all_gather_into_tensor(gathered, small.clone())
    result["all_gather_matches"] = bool(torch.equal(gathered.cpu(), torch.arange(1, world + 1, dtype=gathered.dtype)))

    src = torch.full((world, 4), float(rank + 1), device=device)
    dst = torch.empty(4, device=device)
    dist.reduce_scatter_tensor(dst, src)
    result["reduce_scatter_matches"] = bool(torch.allclose(dst.cpu(), torch.full((4,), float(world * (world + 1) / 2))))

    summed = torch.full((8,), float(rank + 1), device=device)
    dist.all_reduce(summed)
    result["all_reduce_matches"] = bool(torch.allclose(summed.cpu(), torch.full((8,), float(world * (world + 1) / 2))))

    for label, mi_b in (("8MiB", 8), ("64MiB", 64)):
        n = mi_b * 2**20 // 4
        buffer = torch.ones(n, device=device)
        seconds = timed(lambda: dist.all_reduce(buffer))
        result[f"all_reduce_{label}"] = {
            "seconds": seconds,
            "bus_gb_s": (2 * (world - 1) / world * n * 4 / seconds) / 1e9,
            "algorithm_gb_s": (n * 4 / seconds) / 1e9,
        }

    if rank == 0:
        print(json.dumps(result, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
