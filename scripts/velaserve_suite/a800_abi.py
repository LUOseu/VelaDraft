"""Check the A800 serving environments through CPU imports and ELF relocation."""

import argparse
import ast
from collections import Counter
import hashlib
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
from unittest.mock import patch


ENGINE_VERSIONS = {"sglang": "0.5.23", "vllm": "0.22.1"}
TORCH_VERSIONS = {"sglang": "2.14.1+cu130", "vllm": "2.11.0+cu130"}
FLASHINFER_VERSIONS = {"sglang": "0.7.2", "vllm": "0.6.11.post2"}
SOURCE_BINDINGS = {
    "sglang": (
        ("sglang/srt/speculative/spec_info.py", "SpeculativeAlgorithm.create_worker", ("self", "server_args")),
        ("sglang/srt/speculative/dflash_worker_v2.py", "DFlashWorkerV2.__init__",
         ("self", "server_args", "gpu_id", "nccl_port", "target_worker")),
        ("sglang/srt/speculative/dflash_worker_v2.py", "DFlashWorkerV2.forward_batch_generation", ("self", "batch")),
        ("sglang/srt/entrypoints/engine.py", "Engine.async_generate", ("self",)),
        ("flashinfer/prefill.py", "BatchPrefillWithPagedKVCacheWrapper.__init__", ("self", "float_workspace_buffer")),
    ),
    "vllm": (
        ("vllm/v1/engine/async_llm.py", "AsyncLLM.from_engine_args", ("cls", "engine_args")),
        ("vllm/v1/engine/async_llm.py", "AsyncLLM.add_request", ("self", "request_id")),
        ("vllm/v1/attention/backends/flash_attn.py", "FlashAttentionBackend.get_name", ()),
        ("vllm/vllm_flash_attn/flash_attn_interface.py", "flash_attn_varlen_func", ("q", "k", "v")),
    ),
}
NATIVE_LIBRARIES = {
    "sglang": ("sgl_kernel/flash_ops.abi3.so",),
    "vllm": ("vllm/_C.abi3.so", "vllm/_C_stable_libtorch.abi3.so", "vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"),
}
VLLM_VISUAL_SOURCES = {
    "_PINNED_WORKER": "vllm/v1/worker/gpu_model_runner.py",
    "_PINNED_DFLASH": "vllm/v1/spec_decode/dflash.py",
    "_PINNED_BASE": "vllm/v1/spec_decode/llm_base_proposer.py",
}


def source_signature(path, name):
    """Read the callable's arguments without importing the GPU-facing module."""
    node = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for part in name.split("."):
        node = next((child for child in node.body if getattr(child, "name", None) == part), None)
        if node is None:
            return None
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    args = node.args
    return {
        "positional": [arg.arg for arg in (*args.posonlyargs, *args.args)],
        "keyword_only": [arg.arg for arg in args.kwonlyargs],
    }


def linker_errors(output):
    return [
        line.strip() for line in output.splitlines()
        if any(marker in line for marker in (
            "=> not found", "undefined symbol:", "file too short", "not found (required by", "error while loading",
        ))
    ]


def package_check(engine, installed, returncode, output):
    """Accept the reference vLLM tree's sole editable-install metadata mismatch."""
    expected = (
        f"vlm-dflash {installed['vlm-dflash']} has requirement transformers>=5.12, "
        "but you have transformers 5.11.0."
    )
    known = (
        engine == "vllm" and installed["transformers"] == "5.11.0"
        and returncode == 1 and output.strip() == expected
    )
    return {"ok": returncode == 0 or known, "returncode": returncode, "output": output.strip(),
            "known_baseline_mismatch": known}


def sglang_sm80_variant(path):
    """Read the Ampere variant branch of the pinned sgl-kernel loader."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    loader = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_load_architecture_specific_ops")
    hopper = next(node for node in loader.body if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "compute_capability == 90")
    other_gpu = hopper.orelse[0]
    if not isinstance(other_gpu, ast.If) or ast.unparse(other_gpu.test) != "compute_capability is not None":
        raise ValueError("The installed sgl-kernel loader has an unknown Ampere selection branch")
    return next(ast.literal_eval(node.value) for node in other_gpu.body if isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "ops_subdir")


def _source_checks(site, engine):
    checks = []
    for relative, name, positional in SOURCE_BINDINGS[engine]:
        path = site / relative
        signature = source_signature(path, name) if path.is_file() else None
        checks.append({
            "file": relative, "symbol": name, "signature": signature,
            "ok": signature is not None and signature["positional"][:len(positional)] == list(positional),
        })
    return checks


def _elf_checks(site, engine, cuda_link_stub_dir, cuobjdump):
    stub = cuda_link_stub_dir / "libcuda.so.1"
    if not stub.is_symlink() or not stub.resolve(strict=True).is_file():
        raise ValueError(f"Expected a symlink to the CUDA linker stub at {stub}")
    python_shared = Path(sysconfig.get_config_var("LIBDIR")) / f"libpython{sysconfig.get_config_var('LDVERSION')}.so"
    if not python_shared.is_file():
        raise ValueError(f"The CPython shared library is missing: {python_shared}")
    library_dirs = [cuda_link_stub_dir, site / "torch/lib", *sorted(site.glob("nvidia/*/lib"))]
    env = {**os.environ, "LC_ALL": "C", "LD_LIBRARY_PATH": os.pathsep.join(map(str, library_dirs)),
           "LD_PRELOAD": str(python_shared)}
    paths = NATIVE_LIBRARIES[engine]
    selection_rule = None
    if engine == "sglang":
        variant = sglang_sm80_variant(site / "sgl_kernel/load_utils.py")
        selection_rule = "SM90 selects its dedicated variant. Other detected GPUs select the precise variant."
        ampere_library = f"sgl_kernel/{variant}/common_ops.abi3.so"
        paths = (ampere_library, *paths)
    else:
        ampere_library = "vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"

    cubins = subprocess.run([str(cuobjdump), "--list-elf", str(site / ampere_library)],
                            check=True, capture_output=True, text=True, timeout=30).stdout
    cubin_architectures = dict(sorted(Counter(re.findall(r"\bsm_\d+\b", cubins)).items()))
    reports = []
    for relative in paths:
        proc = subprocess.run(["ldd", "-r", str(site / relative)], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        errors = linker_errors(proc.stdout)
        reports.append({
            "file": relative, "ok": proc.returncode == 0 and not errors,
            "returncode": proc.returncode, "errors": errors, "linker_output": proc.stdout.splitlines(),
        })
    return {
        "cuda_link_stub": str(stub.resolve()), "checks": reports,
        "ampere_library": ampere_library, "sglang_selection_rule": selection_rule,
        "embedded_cubin_architectures": cubin_architectures,
    }


def _optional_vllm_visual_plugin(site):
    plugin = Path(__file__).resolve().parents[2] / "vlm_dflash/serving/vllm_visual_worker.py"
    source = ast.parse(plugin.read_text(encoding="utf-8"))
    pins = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in source.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in VLLM_VISUAL_SOURCES
    }
    checks = {}
    for name, relative in VLLM_VISUAL_SOURCES.items():
        actual = hashlib.sha256((site / relative).read_bytes()).hexdigest()
        checks[relative] = {"sha256": actual, "matches_optional_plugin_pin": actual == pins[name]}
    return checks


def _engine_imports(engine, torch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("GPU probing is disabled during the offline ABI check")

    probes = dict.fromkeys(("is_available", "device_count", "get_device_capability", "get_device_properties",
                            "get_device_name", "current_device", "init", "_lazy_init"), unavailable)
    with patch.multiple(torch.cuda, **probes), patch.dict(os.environ, {
        "SGLANG_USE_CPU_ENGINE": "1", "SGLANG_PLUGINS": "velaserve", "VLLM_PLUGINS": "",
    }):
        transformers = importlib.import_module("transformers")
        imports = {"transformers": transformers.__version__}
        if engine == "sglang":
            # Transformers consults this feature predicate while SGLang imports image processing.
            with patch.object(transformers.utils.import_utils, "is_torch_cuda_available", return_value=False), \
                    patch.object(transformers.utils, "is_torch_cuda_available", return_value=False):
                imports[engine] = importlib.import_module(engine).__version__
                plugins = importlib.import_module("sglang.srt.plugins").load_plugins_by_group("sglang.srt.plugins")
                return imports, sorted(plugins)
        imports[engine] = importlib.import_module(engine).__version__
        return imports, []


def run(engine, cuda_link_stub_dir, cuobjdump):
    import torch

    site = Path(sysconfig.get_path("purelib"))
    wheel_cuda_home = site / "nvidia/cu13"
    cuda_home = Path(os.environ.get("CUDA_HOME", wheel_cuda_home)) if engine == "sglang" else wheel_cuda_home
    required_toolchain = ("bin/nvcc", "include/cuda_runtime.h", "include/nvrtc.h", "lib/libnvrtc.so.13")
    if engine == "sglang":
        required_toolchain += ("lib64/libcudart.so", "lib64/stubs/libcuda.so")
    toolchain = {relative: (cuda_home / relative).is_file() for relative in required_toolchain}
    nvcc_targets = subprocess.run([str(cuda_home / "bin/nvcc"), "--list-gpu-code"],
                                  check=True, capture_output=True, text=True, timeout=15).stdout.splitlines()
    package_names = (
        engine, "torch", "torchvision", "flashinfer-python", "nvidia-cuda-nvcc", "nvidia-cuda-nvrtc",
        "transformers", "triton", "numpy", "opencv-python-headless", "matplotlib", "pyarrow", "pandas", "pytest",
        "vlm-dflash",
    )
    package_names += ("sglang-kernel", "decord") if engine == "sglang" else ("flashinfer-cubin",)
    packages = {name: metadata.version(name) for name in package_names}
    cpu_sum = torch.arange(4, device="cpu").sum().item()
    engine_imports, discovered_plugins = _engine_imports(engine, torch)
    imports = {
        "torch": torch.__version__,
        **engine_imports,
        **{name: str(Path(importlib.import_module(name).__file__)) for name in ("cv2", "matplotlib", "pyarrow", "pandas")},
    }

    source = _source_checks(site, engine)
    elf = _elf_checks(site, engine, cuda_link_stub_dir, cuobjdump)
    installed = metadata.distribution("vlm-dflash")
    plugin_group = "sglang.srt.plugins" if engine == "sglang" else "vllm.general_plugins"
    plugins = {entry.name: entry.value for entry in installed.entry_points if entry.group == plugin_group}
    expected_plugin = "velaserve" if engine == "sglang" else "vela_visual_kv"
    pip = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=30)
    pip_check = package_check(engine, packages, pip.returncode, pip.stdout + pip.stderr)
    result = {
        "engine": engine, "python": sys.executable, "environment": sys.prefix,
        "packages": packages, "imports": imports, "cpu_tensor_sum": cpu_sum,
        "torch_cuda_build": torch.version.cuda, "torch_cxx11_abi": torch.compiled_with_cxx11_abi(),
        "toolchain": {"cuda_home": str(cuda_home), "wheel_cuda_home": str(wheel_cuda_home),
                      "files": toolchain, "compiler_targets_sm80": "sm_80" in nvcc_targets},
        "source_bindings": source, "native_linkage": elf, "registered_entry_points": plugins,
        "sglang_discovered_plugins_cpu_mode": discovered_plugins,
        "pip_check": pip_check,
    }
    if engine == "vllm":
        result["optional_visual_plugin_source"] = _optional_vllm_visual_plugin(site)
    result["ok"] = (
        packages[engine] == ENGINE_VERSIONS[engine]
        and imports[engine] == ENGINE_VERSIONS[engine]
        and packages["flashinfer-python"] == FLASHINFER_VERSIONS[engine]
        and torch.__version__ == TORCH_VERSIONS[engine]
        and torch.version.cuda == "13.0" and cpu_sum == 6
        and all(toolchain.values()) and "sm_80" in nvcc_targets and expected_plugin in plugins
        and (engine != "sglang" or "velaserve" in discovered_plugins)
        and all(check["ok"] for check in (*source, *elf["checks"]))
        and "sm_80" in elf["embedded_cubin_architectures"]
        and pip_check["ok"]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=ENGINE_VERSIONS)
    parser.add_argument("--cuda-link-stub-dir", required=True, type=Path,
                        help="directory with a libcuda.so.1 symlink to the offline CUDA linker stub")
    parser.add_argument("--cuobjdump", default="/usr/local/cuda-12.8/bin/cuobjdump", type=Path,
                        help="CUDA binary inspection tool for listing embedded cubin architectures")
    args = parser.parse_args()
    report = run(args.engine, args.cuda_link_stub_dir, args.cuobjdump)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
