import gzip
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from vlm_dflash.eval.native_forensic_runtime import VerifierAuditWorker, vllm_options
from vlm_dflash.eval.native_forensics import (
    attach_replay,
    audit,
    first_difference,
    input_panel,
    read_artifact,
    repetition_signal,
)


def make_input():
    return {
        "target": "/local/model",
        "draft": "/local/draft",
        "dtype": "bfloat16",
        "max_images": 1,
        "pixels": {"min_pixels": 64, "max_pixels": 512},
        "max_model_len": 32,
        "max_new_tokens": 4,
        "block_size": 8,
        "gpu_memory_utilization": 0.8,
        "stop_token_ids": [9],
        "items": [
            {"id": key, "images": [{"path": f"/local/{key}.png", "sha256": key * 64}],
             "prompt": f"prompt-{key}", "expected_prompt_ids": [1, token]}
            for key, token in (("a", 2), ("b", 3))
        ],
    }


def make_scores(tokens):
    return [[{"token_id": token, "logprob": -1.0}, {"token_id": 7, "logprob": -1.375}]
            for token in tokens]


def transcript(panel, arm, tokens, *, mode="vllm-bf16", traces=False):
    strict = mode == "vllm-fp32"
    dtype = "float32" if strict else "bfloat16"
    backend = "FlexAttentionImpl" if strict else "FlashAttentionImpl"
    runtime = {
        "target_dtype": dtype,
        "draft_dtype": None if arm == "ar" else dtype,
        "target_attention": [backend],
        "draft_attention": [] if arm == "ar" else [backend],
        "speculative_tokens": None if arm == "ar" else 7,
        "kv_cache_dtype": dtype,
        "float32_matmul_precision": "highest",
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "batch_invariant": False,
    }
    rows = []
    for item, output in zip(panel["items"], tokens, strict=True):
        row = {"id": item["id"], "prompt_ids": item["expected_prompt_ids"], "tokens": output,
               "rounds": None if arm == "ar" else 2, "finish_reason": "stop" if output[-1] == 9 else "length"}
        if traces:
            row["trace"] = {"prompt_ids": row["prompt_ids"], "tokens": row["tokens"],
                            "finish_reason": row["finish_reason"], "score_kind": "native_raw_logprob",
                            "scores": make_scores(output)}
        rows.append(row)
    return {
        "format": "vela-native-verifier-arm-v1", "mode": mode, "status": "complete",
        "engine": "vllm", "engine_version": "0.22.1", "arm": arm, "runtime": runtime,
        "panel_sha256": input_panel(panel),
        "sampler": {"temperature": 0, "max_tokens": 4, "stop_token_ids": [9], "detokenize": False},
        "target_identity": {"config.json": "abcd"}, "draft_weights": None if arm == "ar" else {"model": arm},
        "samples": rows,
    }


def test_first_difference_preserves_early_stop_and_partial_match():
    case = first_difference([1, 2, 3, 9], [1, 2])
    assert case == {
        "output_offset": 2, "matched_prefix_tokens": 2, "partial_match": 0.5,
        "kind": "continuation_length", "ar_token_id": 3, "spec_token_id": None,
    }
    assert first_difference([1, 2], [1, 2]) is None


def test_native_ar_margin_requires_exact_trace_and_same_prefix():
    panel = make_input()
    ar = transcript(panel, "ar", [[5, 6, 8, 9], [5, 8, 6, 9]], traces=True)
    spec = transcript(panel, "branch", [[5, 7, 8, 9], [5, 7, 6, 9]], traces=True)
    ar["samples"][1]["trace"]["tokens"] = [5, 8, 4, 9]
    spec["samples"][0]["trace"]["scores"][1] = [
        {"token_id": 7, "logprob": -1.0}, {"token_id": 6, "logprob": -1.0},
    ]
    report = audit(panel, ar, {"branch": spec}, expected_rows=2)
    result = report["bf16"]["arms"]["branch"]
    case = result["cases"][0]
    assert case["ar_tokens"] == [5, 6, 8, 9]
    assert case["spec_tokens"] == [5, 7, 8, 9]
    diff = case["first_difference"]
    assert diff["output_offset"] == 1
    assert diff["partial_match"] == 0.25
    assert diff["reference_margin"]["top1_top2"] == pytest.approx(0.375)
    assert diff["reference_margin"]["ar_minus_spec_token"] == pytest.approx(0.375)
    assert diff["spec_margin"]["top1_top2"] == 0.0
    assert result["cases"][1]["first_difference"]["reference_margin"]["status"] == "trace_transcript_differs"
    assert result["summary"]["narrow_reference_margins"] == 1
    assert report["strict"]["status"] == "unavailable"


def test_archived_trace_attachment_requires_original_native_continuation():
    panel = make_input()
    ar = transcript(panel, "ar", [[5, 6, 8, 9], [5, 8, 6, 9]], traces=True)
    legacy = {key: ar[key] for key in ("engine", "engine_version", "samples")}
    legacy["samples"] = [{"prompt_ids": row["prompt_ids"], "tokens": list(row["tokens"])}
                         for row in ar["samples"]]
    ar["samples"][1]["tokens"] = [4, 6, 8, 9]
    attached = attach_replay(panel, legacy, ar, "ar")
    assert attached["samples"][0]["trace"]["tokens"] == [5, 6, 8, 9]
    assert attached["samples"][1]["tokens"] == [5, 8, 6, 9]
    assert "trace" not in attached["samples"][1]
    assert "differs" in attached["samples"][1]["trace_error"]
    assert "trace" not in legacy["samples"][0]


def test_repetition_screen_keeps_token_period_and_offsets():
    assert repetition_signal([1, 2] * 8 + [3]) == {"period": 2, "repetitions": 8, "last_output_offset": 15}
    assert repetition_signal([1, 2] * 7 + [3, 1, 2]) is None


def test_exact_strict_gate_checks_closed_cohort_and_native_mode():
    panel = make_input()
    tokens = [[5, 6, 8, 9], [5, 8, 6, 9]]
    ar = transcript(panel, "ar", tokens)
    spec = transcript(panel, "branch", [[5, 7, 8, 9], tokens[1]])
    fp32_ar = transcript(panel, "ar", tokens, mode="vllm-fp32")
    fp32_spec = transcript(panel, "branch", tokens, mode="vllm-fp32")
    fp32_spec["samples"].reverse()
    result = audit(panel, ar, {"branch": spec}, strict_ar=fp32_ar, strict_specs={"branch": fp32_spec},
                   expected_rows=2)
    assert result["strict"]["status"] == "pass"
    assert result["bf16"]["arms"]["branch"]["summary"]["exact"] == 1
    assert result["strict"]["same_engine_as_bf16"] is True

    fp32_spec["runtime"]["cuda_matmul_allow_tf32"] = True
    result = audit(panel, ar, {"branch": spec}, strict_ar=fp32_ar, strict_specs={"branch": fp32_spec},
                   expected_rows=2)
    assert result["strict"]["status"] == "incomplete"

    fp32_spec["runtime"]["cuda_matmul_allow_tf32"] = False
    fp32_spec["samples"][0]["rounds"] = 0
    result = audit(panel, ar, {"branch": spec}, strict_ar=fp32_ar, strict_specs={"branch": fp32_spec},
                   expected_rows=2)
    assert result["strict"]["status"] == "incomplete"


def test_strict_disagreement_and_missing_arm_are_kept():
    panel = make_input()
    tokens = [[5, 6, 8, 9], [5, 8, 6, 9]]
    ar = transcript(panel, "ar", tokens)
    drafts = {name: transcript(panel, name, tokens) for name in ("branch", "other")}
    strict_ar = transcript(panel, "ar", tokens, mode="vllm-fp32")
    strict_sd = transcript(panel, "branch", [[5, 6, 7, 9], tokens[1]], mode="vllm-fp32")
    strict_sd["samples"][0]["native_trace"] = {
        "prompt_ids": [1, 2], "tokens": [5, 6, 7, 9], "finish_reason": "stop",
        "forwards": [{"logical_start": 2, "mrope_positions": [[7, 8], [7, 8], [7, 8]],
                      "target_kv": {"block_table": [41], "write_slots": [658, 659]}}],
    }
    report = audit(panel, ar, drafts, strict_ar=strict_ar, strict_specs={"branch": strict_sd},
                   expected_rows=2)
    strict = report["strict"]
    assert strict["status"] == "mismatch"
    assert strict["arms"]["other"]["status"] == "unavailable"
    divergence = strict["arms"]["branch"]["cases"][0]["first_difference"]
    assert divergence["spec_state"]["forwards"][0]["mrope_positions"] == [8, 8, 8]
    assert divergence["spec_state"]["forwards"][0]["target_kv"]["write_slots"] == [658, 659]


def test_archived_vllm_rows_require_whole_panel_and_exact_prompts(tmp_path):
    panel = make_input()
    ar = transcript(panel, "ar", [[3, 4, 8, 9], [4, 5, 6, 9]])
    sd = transcript(panel, "branch", [[3, 7, 8, 9], [4, 5, 6, 9]])
    legacy = [{key: value for key, value in arm.items() if key in ("engine", "engine_version", "samples")}
              for arm in (ar, sd)]
    for arm in legacy:
        for row in arm["samples"]:
            row.pop("id")
    raw = tmp_path / "ar.json.gz"
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        json.dump(legacy[0], stream)
    report = audit(panel, read_artifact(raw), {"branch": legacy[1]}, expected_rows=2)
    assert report["bf16"]["arms"]["branch"]["summary"]["disagreements"] == 1
    assert report["bf16"]["arms"]["branch"]["cases"][0]["first_difference"]["reference_margin"]["status"] == "unavailable"
    legacy[1]["samples"].reverse()
    report = audit(panel, legacy[0], {"branch": legacy[1]}, expected_rows=2)
    assert report["bf16"]["arms"]["branch"]["summary"]["invalid_pairs"] == 2
    with pytest.raises(ValueError, match="Expected 32"):
        audit(panel, legacy[0], {"branch": legacy[1]})


def test_fp32_vllm_switches_to_a_bidirectional_dtype_safe_backend():
    bf16 = vllm_options(make_input(), "/local/model", "/local/draft", mode="vllm-bf16")
    strict = vllm_options(make_input(), "/local/model", "/local/draft", mode="vllm-fp32")
    assert bf16["attention_config"]["backend"] == "FLASH_ATTN"
    assert bf16["speculative_config"]["num_speculative_tokens"] == 7
    assert strict["dtype"] == "float32"
    assert strict["attention_config"]["backend"] == "FLEX_ATTENTION"
    assert strict["speculative_config"]["attention_backend"] == "FLEX_ATTENTION"
    assert strict["skip_mm_profiling"] is True
    assert "skip_mm_profiling" not in bf16
    for key in ("enable_prefix_caching", "async_scheduling", "max_model_len", "mm_processor_kwargs",
                "enforce_eager", "max_num_seqs", "limit_mm_per_prompt"):
        assert strict[key] == bf16[key]
    assert strict["max_num_seqs"] == 1


def test_vllm_state_hook_observes_predicting_mrope_and_physical_kv_slots(monkeypatch):
    torch = pytest.importorskip("torch")
    name = "language_model.model.layers.0.self_attn.attn"
    entry = SimpleNamespace(query_start_loc=torch.tensor([0, 2]), seq_lens=torch.tensor([5]),
                            block_table=torch.tensor([[3, 4, 5]]), slot_mapping=torch.tensor([9, 10]))
    forward_context = ModuleType("vllm.forward_context")
    forward_context.get_forward_context = lambda: SimpleNamespace(attn_metadata={name: entry})
    monkeypatch.setitem(sys.modules, "vllm.forward_context", forward_context)

    class Model(torch.nn.Module):
        def forward(self, *, input_ids, positions):
            return input_ids

    cache = torch.arange(128, dtype=torch.float32).reshape(2, 8, 2, 1, 4)
    worker = VerifierAuditWorker()
    worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(
        static_forward_context={name: SimpleNamespace(kv_cache=cache, impl=object())},
    ))
    worker.model_runner = SimpleNamespace(
        model=Model(), cache_config=SimpleNamespace(block_size=2), input_batch=SimpleNamespace(req_ids=["q"]),
        requests={"q": SimpleNamespace(num_computed_tokens=3, mrope_position_delta=-4, output_token_ids=[7])},
    )
    worker.verifier_audit_state_start(4)
    worker.model_runner.model(input_ids=torch.tensor([6, 7]), positions=torch.tensor([[12, 13]] * 3))
    state, = worker.verifier_audit_state_end()
    assert state["mrope_positions"] == [[12, 13]] * 3
    assert state["request_before_sampling"]["mrope_position_delta"] == -4
    assert state["target_kv"]["write_slots"] == [9, 10]
    assert state["cache_contents"]["sampled_history_slots"] == [7, 8]
    hashes = state["cache_contents"]["first_last_layer_post_forward"][name]
    assert hashes["dtype"] == "float32"
    assert len(hashes["key_sha256"]) == len(hashes["value_sha256"]) == 64


def test_cli_writes_summary_before_failing_required_strict_gate(tmp_path):
    panel = make_input()
    tokens = [[5, 6, 8, 9], [5, 8, 6, 9]]
    ar = transcript(panel, "ar", tokens)
    spec = transcript(panel, "branch", tokens)
    source, ar_path, spec_path, output = (tmp_path / name for name in ("input.json", "ar.json", "sd.json", "report.json"))
    for path, payload in ((source, panel), (ar_path, ar), (spec_path, spec)):
        path.write_text(json.dumps(payload))
    script = Path(__file__).resolve().parents[1] / "scripts/audit_native_verifier.py"
    result = subprocess.run(
        [sys.executable, str(script), "compare", "--input", str(source), "--ar", str(ar_path),
         "--spec", f"branch={spec_path}", "--expect-rows", "2", "--require-strict", "--output", str(output)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "Strict panel status: unavailable" in result.stdout
    written = json.loads(output.read_text())
    assert written["bf16"]["arms"]["branch"]["summary"]["exact"] == 2
    assert written["strict"]["status"] == "unavailable"
