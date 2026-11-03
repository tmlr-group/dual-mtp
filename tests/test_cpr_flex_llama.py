"""Regression tests for packed FlexAttention CPR on Llama backbones."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from dualmtp.models.model import DualMTPModel


def _tiny_llama(*, seed=23, hidden_size=64, num_hidden_layers=2):
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=47,
        hidden_size=hidden_size,
        intermediate_size=2 * hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4 if hidden_size >= 64 else 2,
        num_key_value_heads=2 if hidden_size >= 64 else 1,
        max_position_embeddings=128,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "sdpa"
    base_model = LlamaForCausalLM(config)
    wrapper_config = SimpleNamespace(head_num=0)
    return DualMTPModel(base_model, wrapper_config)


def _branch_loss(full_hidden, masked_hidden):
    full_weights = torch.linspace(
        0.2,
        1.1,
        full_hidden.numel(),
        device=full_hidden.device,
    ).reshape_as(full_hidden)
    masked_weights = torch.linspace(
        1.2,
        0.3,
        masked_hidden.numel(),
        device=masked_hidden.device,
    ).reshape_as(masked_hidden)
    return (full_hidden.square() * full_weights).mean() + (
        masked_hidden.square() * masked_weights
    ).mean()


@pytest.mark.parametrize("packed_length_bucket", [128, 64, 32])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
def test_llama_packed_cpr_matches_sdpa_hidden_loss_and_all_parameter_gradients(
    packed_length_bucket,
):
    reference_model = _tiny_llama().cuda().float().train()
    flex_model = copy.deepcopy(reference_model)
    input_ids = torch.tensor([[3, 5, 8, 13, 21, 34, 2, 7, 11, 16]], device="cuda")
    attention_mask = torch.ones_like(input_ids)
    masked_attention_mask = attention_mask.clone()
    masked_attention_mask[0, [3, 7]] = 0

    reference_full = reference_model.get_hidden_states(input_ids, attention_mask)
    reference_masked = reference_model.get_hidden_states(input_ids, masked_attention_mask)
    reference_loss = _branch_loss(reference_full, reference_masked)
    reference_loss.backward()

    flex_full, flex_masked, stats = flex_model.get_dual_hidden_states_cpr_flex(
        input_ids,
        attention_mask,
        masked_attention_mask,
        packed_length_bucket=packed_length_bucket,
    )
    flex_loss = _branch_loss(flex_full, flex_masked)
    flex_loss.backward()

    torch.testing.assert_close(flex_full, reference_full, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(flex_masked, reference_masked, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(flex_loss, reference_loss, rtol=2e-4, atol=2e-5)
    assert stats["prefix_lengths"] == [3]
    assert stats["recompute_start_positions"] == [3]
    assert stats["actual_packed_tokens"] == 17
    assert stats["kernel_packed_tokens"] == packed_length_bucket
    assert stats["packed_padding_tokens"] == packed_length_bucket - 17

    reference_gradients = {
        name: parameter.grad for name, parameter in reference_model.named_parameters()
    }
    flex_gradients = {name: parameter.grad for name, parameter in flex_model.named_parameters()}
    assert flex_gradients.keys() == reference_gradients.keys()
    for name, reference_gradient in reference_gradients.items():
        if reference_gradient is None:
            assert flex_gradients[name] is None
            continue
        assert flex_gradients[name] is not None
        torch.testing.assert_close(
            flex_gradients[name],
            reference_gradient,
            rtol=2e-3,
            atol=2e-5,
            msg=lambda message, name=name: f"gradient mismatch for {name}: {message}",
        )


@pytest.mark.parametrize(
    ("packed_length_bucket", "expected_kernel_tokens"),
    [(64, 192), (32, 160)],
)
def test_llama_dispatch_preserves_sub_block_bucket_stats_on_cpu(
    monkeypatch,
    packed_length_bucket,
    expected_kernel_tokens,
):
    model = _tiny_llama(hidden_size=16, num_hidden_layers=1).float().eval()
    backbone = model._get_transformer_backbone()
    sequence_length = 90
    recompute_start = 35
    actual_packed_tokens = sequence_length + sequence_length - recompute_start
    captured = {}

    def fake_forward(*, input_ids, attention_mask, position_ids, **kwargs):
        captured["packed_length"] = input_ids.shape[1]
        captured["block_mask"] = attention_mask
        hidden = torch.arange(
            input_ids.shape[1],
            dtype=torch.float32,
        ).view(1, -1, 1)
        return SimpleNamespace(last_hidden_state=hidden.expand(-1, -1, 16))

    monkeypatch.setattr(backbone, "forward", fake_forward)
    input_ids = torch.arange(sequence_length).remainder(47).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    masked_attention_mask = attention_mask.clone()
    masked_attention_mask[0, recompute_start] = 0

    full_hidden, masked_hidden, stats = model.get_dual_hidden_states_cpr_flex(
        input_ids,
        attention_mask,
        masked_attention_mask,
        block_size=128,
        packed_length_bucket=packed_length_bucket,
    )

    assert captured["packed_length"] == expected_kernel_tokens
    assert captured["block_mask"].seq_lengths == (
        expected_kernel_tokens,
        expected_kernel_tokens,
    )
    assert full_hidden.shape == (1, sequence_length, 16)
    assert masked_hidden.shape == full_hidden.shape
    torch.testing.assert_close(
        masked_hidden[0, :recompute_start, 0],
        torch.arange(recompute_start, dtype=torch.float32),
    )
    torch.testing.assert_close(
        masked_hidden[0, recompute_start:, 0],
        torch.arange(sequence_length, actual_packed_tokens, dtype=torch.float32),
    )
    assert stats["actual_packed_tokens"] == actual_packed_tokens
    assert stats["kernel_packed_tokens"] == expected_kernel_tokens
    assert stats["packed_padding_tokens"] == expected_kernel_tokens - actual_packed_tokens
    assert stats["flex_block_size"] == 128
    assert stats["packed_length_bucket"] == packed_length_bucket
    assert backbone.config._attn_implementation == "sdpa"


def test_llama_no_mask_reuses_the_full_tensor_on_cpu():
    model = _tiny_llama(hidden_size=16, num_hidden_layers=1).float().eval()
    input_ids = torch.tensor([[3, 5, 8, 13, 21, 34, 2]])
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        full_hidden, masked_hidden, stats = model.get_dual_hidden_states_cpr_flex(
            input_ids,
            attention_mask,
            attention_mask,
        )

    assert full_hidden is masked_hidden
    assert stats["prefix_lengths"] == [7]
    assert stats["recompute_start_positions"] == [7]
    assert stats["actual_packed_tokens"] == 7
    assert stats["kernel_packed_tokens"] == 7
    assert stats["packed_padding_tokens"] == 0
