"""Causal and variable-prefix invariants of the parallel EAGLE network."""

import pytest
import torch
from transformers import LlamaConfig

from vlm_dflash.peagle.model import PEagleDraftModel


def tiny_model(layers=1):
    config = LlamaConfig(
        hidden_size=16, intermediate_size=64, num_attention_heads=2, num_key_value_heads=2,
        num_hidden_layers=layers, rms_norm_eps=1e-6, target_layer_ids=[1, 17, 33],
        mask_token_id=0, block_size=5,
    )
    return PEagleDraftModel(config)


@pytest.mark.parametrize("layers", [1, 2])
def test_right_padded_prefixes_match_independent_causal_queries(layers):
    torch.manual_seed(17)
    model = tiny_model(layers)
    tokens = torch.randn(3, 7, 16, requires_grad=True)
    hidden = torch.randn(3, 7, 48, requires_grad=True)
    lengths = torch.tensor([4, 1, 7])
    batch = model(tokens, hidden, 4, prefix_lengths=lengths)
    assert batch.shape == (3, 4, 16)
    # Shorter drafts must agree even after adding more placeholders.
    for row, length in enumerate(lengths.tolist()):
        for depth in (1, 2, 4):
            single = model(tokens[row:row + 1, :length], hidden[row:row + 1, :length], depth)
            torch.testing.assert_close(single[0], batch[row, :depth])

    batch[..., 0].sum().backward()
    for row, length in enumerate(lengths.tolist()):
        for stream in (tokens, hidden):
            assert stream.grad[row, :length].abs().sum() > 0
            assert stream.grad[row, length:].count_nonzero() == 0
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert model.mask_embedding.grad.norm() > 0 and model.mask_hidden.grad.norm() > 0


def test_first_prediction_is_independent_of_both_shared_placeholders():
    torch.manual_seed(23)
    model = tiny_model(2)
    tokens = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    hidden = torch.randn(2, 5, 48, dtype=torch.bfloat16)
    lengths = torch.tensor([2, 5], dtype=torch.int32)
    with torch.no_grad():
        before = model(tokens, hidden, 4, prefix_lengths=lengths)
        model.mask_embedding.normal_()
        model.mask_hidden.normal_()
        after = model(tokens, hidden, 4, prefix_lengths=lengths)
    torch.testing.assert_close(before[:, 0], after[:, 0], rtol=0, atol=0)
    assert not torch.allclose(before[:, 1:], after[:, 1:])


def test_invalid_anchor_or_depth_cannot_select_future_states():
    model = tiny_model()
    tokens, hidden = torch.randn(1, 3, 16), torch.randn(1, 3, 48)
    for lengths in (torch.tensor([0]), torch.tensor([4]), torch.tensor([2.5]), torch.tensor([1, 2])):
        with pytest.raises(ValueError, match="refix length"):
            model(tokens, hidden, 4, prefix_lengths=lengths)
    for depth in (0, 5):
        with pytest.raises(ValueError, match="depth"):
            model(tokens, hidden, depth)
    with pytest.raises(ValueError, match="aligned"):
        model(tokens, hidden[:, :2], 4)
