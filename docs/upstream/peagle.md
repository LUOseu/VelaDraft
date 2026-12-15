# Upstream audit — P-EAGLE

**Experimental architecture adaptation.** The VelaDraft plugin implements
parallel proposals and forward-KL training on captured multimodal features.
Training and checkpoint parity with upstream remain unverified.

## Sources inspected

- Hui et al., [P-EAGLE: Parallel-Drafting EAGLE with Scalable Training](https://arxiv.org/abs/2602.01469),
  sections 2–4. The [authors' vLLM overview](https://vllm-project.github.io/2026/03/13/p-eagle.html)
  links the training and serving implementations.
- Training reference [vllm-project/speculators](https://github.com/vllm-project/speculators/tree/db305f14c362c7edb89f99782f1943a8936f61ec/src/speculators/models/peagle)
  at `db305f14c362c7edb89f99782f1943a8936f61ec`,
  [Apache-2.0](https://github.com/vllm-project/speculators/blob/db305f14c362c7edb89f99782f1943a8936f61ec/LICENSE).
  VelaDraft has no runtime dependency on Speculators.

## Mapping to VelaDraft

| Reference | Local implementation |
| --- | --- |
| Paper §2 and `peagle/core.py` combine the next-token input with shared placeholders for later predictions. | `PEagleDraftModel` projects three target layers, combines them with token embeddings in a Llama-style first layer and uses causal attention with 1D RoPE. An optional second layer processes the fused states. |
| The paper trains the token embeddings. The reference looks up a mask token and learns a shared hidden state. | The target embedding table and vocabulary projection stay frozen. The drafter learns a separate mask embedding and shared hidden vector. |
| `peagle/data.py` samples fewer positions at greater depths (COD). `peagle/attention.py` isolates prediction chains in a packed sequence. | The trainer samples anchors and evaluates their prefixes independently, keeping every available depth up to the answer boundary. This avoids packed masking but repeats prefix computation. |
| `peagle/metrics.py` defaults to KL and measures greedy agreement per depth. [The eager loss](https://github.com/vllm-project/speculators/blob/db305f14c362c7edb89f99782f1943a8936f61ec/src/speculators/losses/eager.py) uses the teacher distribution as the KL target. | The trainer projects captured post-normalization states with the frozen target output head. At zero-based depth `d`, teacher state `a+d` supervises token `a+d+1` for anchor `a`. |

The [offline recipes](../algorithms/peagle.md) use VelaDraft checkpoints
and a sequential greedy verifier. The paper's long-context mask
precomputation, sequence partitioning and vLLM parallel verification
are outside this implementation.
