"""Keep independent native exact-AR and target-verify CUDA graphs."""


def dual_verify_runner_class(verify_cls, ar_cls):
    class DualVerifyGraph(verify_cls):
        def __init__(self, runner):
            if getattr(runner, "lora_manager", None) is not None:
                raise ValueError("VelaServe dual target graphs require a target without LoRA.")
            super().__init__(runner)
            if getattr(self, "ragged_verify_mode", False):
                raise ValueError("VelaServe requires a fixed-width native full verification graph.")
            # The native graph constructor stages mode-specific mutable
            # attention metadata. Both backends alias the same KV pool.
            ar_backend = runner._get_attention_backend(init_new_workspace=True)
            if ar_backend is self.attn_backend:
                raise RuntimeError("Exact AR requires its own target attention metadata.")
            self.vela_exact_ar_runner = ar_cls(runner, attn_backend=ar_backend)

        def can_run_graph(self, batch):
            if batch.forward_mode.is_decode():
                return self.vela_exact_ar_runner.can_run_graph(batch)
            # A packed batch may retain DFlash's full logical block width in
            # spec_info. The stock runner does not test physical token count
            # for DFlash, and only consults the batch graph flag for MLP sync.
            # Reject compact forward/capture work at the native boundary.
            return (
                batch.forward_mode.is_target_verify()
                and getattr(getattr(batch, "spec_info", None), "ragged_verify_layout", None) is None
                and batch.input_ids.numel() == batch.batch_size * self.captured_req_width
                and super().can_run_graph(batch)
            )

        def execute(self, batch, *args, **kwargs):
            if batch.forward_mode.is_decode():
                return self.vela_exact_ar_runner.execute(batch, *args, **kwargs)
            return super().execute(batch, *args, **kwargs)

    return DualVerifyGraph


def install_dual_verify_graph(target_runner):
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    stock_graph = target_runner._decode_cuda_graph_runner_cls()

    class ExactARGraph(stock_graph):
        def __init__(self, runner, *, attn_backend):
            spec_algorithm = runner.spec_algorithm
            hidden_width = runner.get_aux_hidden_states_width()
            prior_width = vars(runner).get("get_aux_hidden_states_width")
            runner.spec_algorithm = SpeculativeAlgorithm.NONE
            runner.get_aux_hidden_states_width = lambda: hidden_width
            try:
                super().__init__(runner, attn_backend=attn_backend)
            finally:
                runner.spec_algorithm = spec_algorithm
                if prior_width is None:
                    del runner.get_aux_hidden_states_width
                else:
                    runner.get_aux_hidden_states_width = prior_width

        def get_spec_info(self, num_tokens):
            self.capture_hidden_mode = CaptureHiddenMode.FULL
            return None

    paired = dual_verify_runner_class(stock_graph, ExactARGraph)
    target_runner._decode_cuda_graph_runner_cls = lambda: paired
