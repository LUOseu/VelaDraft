def test_native_source_signature_uses_static_inspection(tmp_path):
    from scripts.velaserve_suite.a800_abi import source_signature

    source = tmp_path / "worker.py"
    source.write_text(
        "raise RuntimeError('this module must not be imported')\n"
        "class Worker:\n"
        "    async def propose(self, batch, /, cap=None, *, timing=False): pass\n",
        encoding="utf-8",
    )
    assert source_signature(source, "Worker.propose") == {
        "positional": ["self", "batch", "cap"],
        "keyword_only": ["timing"],
    }
    assert source_signature(source, "Worker.missing") is None


def test_linker_errors_distinguish_missing_libraries_and_undefined_symbols():
    from scripts.velaserve_suite.a800_abi import linker_errors

    assert linker_errors(
        "libtorch.so => /env/torch/lib/libtorch.so (0x1234)\n"
        "libcustom.so => not found\n"
        "undefined symbol: _ZN5torch4test (native.abi3.so)\n"
    ) == ["libcustom.so => not found", "undefined symbol: _ZN5torch4test (native.abi3.so)"]
    assert linker_errors("libcuda.so.1: file too short\n") == ["libcuda.so.1: file too short"]


def test_ampere_library_is_selected_from_loader_source(tmp_path):
    from scripts.velaserve_suite.a800_abi import sglang_sm80_variant

    loader = tmp_path / "load_utils.py"
    loader.write_text(
        "def _load_architecture_specific_ops():\n"
        "    compute_capability = probe_gpu()\n"
        "    if compute_capability == 90:\n"
        "        ops_subdir = 'sm90'\n"
        "    elif compute_capability is not None:\n"
        "        ops_subdir = 'precise'\n"
        "    else:\n"
        "        ops_subdir = 'cpu-fallback'\n",
        encoding="utf-8",
    )
    assert sglang_sm80_variant(loader) == "precise"


def test_vllm_pip_check_accepts_only_the_exact_reference_diagnostic():
    from scripts.velaserve_suite.a800_abi import package_check

    installed = {"vlm-dflash": "0.3.1", "transformers": "5.11.0"}
    known = "vlm-dflash 0.3.1 has requirement transformers>=5.12, but you have transformers 5.11.0."
    assert package_check("vllm", installed, 1, known)["known_baseline_mismatch"]
    assert not package_check("vllm", installed, 1, known + "\nAnother missing package.")["ok"]
    assert not package_check("sglang", installed, 1, known)["ok"]
