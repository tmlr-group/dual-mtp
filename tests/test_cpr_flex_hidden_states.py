"""Regression tests for the packed Qwen2 FlexAttention CPR kernel."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Model

from dualmtp.models.cpr import (
    _gather_token_metadata,
    _make_packed_block_mask,
)
from dualmtp.models.qwen2 import qwen2_packed_flex_cpr
from dualmtp.models.model import DualMTPModel


def _tiny_cuda_model(seed=17):
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=47,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "sdpa"
    base_model = Qwen2ForCausalLM(config)
    wrapper_config = SimpleNamespace(head_num=0)
    return DualMTPModel(base_model, wrapper_config).cuda().float().train()


def _tiny_cpu_model(seed=19):
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=47,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "sdpa"
    base_model = Qwen2ForCausalLM(config)
    wrapper_config = SimpleNamespace(head_num=0)
    return DualMTPModel(base_model, wrapper_config).float().eval()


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
def test_packed_flex_cpr_matches_sdpa_hidden_states_and_all_parameter_gradients(
    packed_length_bucket,
):
    reference_model = _tiny_cuda_model()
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
        prefix_bucket_size=1,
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
    assert stats["packed_length_bucket"] == packed_length_bucket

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


def _packed_token_metadata(
    *,
    sequence_length,
    recompute_start,
    packed_length,
    attention_mask,
    masked_attention_mask,
):
    actual_packed_length = sequence_length + sequence_length - recompute_start
    metadata = torch.zeros((1, packed_length, 4), dtype=torch.long)
    metadata[:, :, 0] = 2
    metadata[0, :sequence_length, 0] = 0
    metadata[0, sequence_length:actual_packed_length, 0] = 1
    metadata[0, :sequence_length, 1] = torch.arange(sequence_length)
    metadata[0, sequence_length:actual_packed_length, 1] = torch.arange(
        recompute_start,
        sequence_length,
    )
    metadata[0, :sequence_length, 2] = attention_mask
    metadata[0, sequence_length:actual_packed_length, 2] = masked_attention_mask[recompute_start:]
    metadata[0, :recompute_start, 3] = 1
    return metadata


def test_tensorized_metadata_lookup_is_nested_vmap_compatible_and_exact():
    batch_size = 3
    packed_length = 11
    metadata_width = 4
    metadata = torch.arange(
        batch_size * packed_length * metadata_width,
        dtype=torch.long,
    ).reshape(batch_size, packed_length, metadata_width)
    flat_metadata = metadata.reshape(-1)

    def lookup(batch_idx, token_idx, column):
        return _gather_token_metadata(
            flat_metadata,
            batch_idx,
            token_idx,
            packed_length=packed_length,
            metadata_width=metadata_width,
            column=column,
        )

    batch_indices = torch.arange(batch_size)
    token_indices = torch.arange(packed_length)
    for column in range(metadata_width):
        actual = torch.vmap(
            torch.vmap(
                lambda batch_idx, token_idx: lookup(batch_idx, token_idx, column),
                in_dims=(None, 0),
            ),
            in_dims=(0, None),
        )(batch_indices, token_indices)
        torch.testing.assert_close(actual, metadata[:, :, column])


@pytest.mark.parametrize("packed_length", [160, 192])
def test_block_mask_is_exact_when_packed_length_is_not_a_multiple_of_block_size(
    packed_length,
):
    sequence_length = 90
    recompute_start = 35
    actual_packed_length = sequence_length + sequence_length - recompute_start
    attention_mask = torch.ones(sequence_length, dtype=torch.long)
    masked_attention_mask = attention_mask.clone()
    masked_attention_mask[[35, 54, 89]] = 0
    metadata = _packed_token_metadata(
        sequence_length=sequence_length,
        recompute_start=recompute_start,
        packed_length=packed_length,
        attention_mask=attention_mask,
        masked_attention_mask=masked_attention_mask,
    )

    block_mask = _make_packed_block_mask(
        token_metadata=metadata,
        packed_length=packed_length,
        block_size=128,
    )

    query_branch = metadata[0, :, 0, None]
    key_branch = metadata[0, None, :, 0]
    query_position = metadata[0, :, 1, None]
    key_position = metadata[0, None, :, 1]
    key_visible = metadata[0, None, :, 2].bool()
    key_is_shared_prefix = metadata[0, None, :, 3].bool()
    expected_element_mask = (
        (query_branch == 0) & (key_branch == 0) & (key_position <= query_position) & key_visible
    ) | (
        (query_branch == 1)
        & (((key_branch == 0) & key_is_shared_prefix) | (key_branch == 1))
        & (key_position <= query_position)
        & key_visible
    )

    indices = torch.arange(packed_length)
    actual_element_mask = block_mask.mask_mod(
        torch.tensor(0),
        torch.tensor(0),
        indices[:, None],
        indices[None, :],
    )
    torch.testing.assert_close(actual_element_mask, expected_element_mask)
    assert not actual_element_mask[actual_packed_length:].any()
    assert not actual_element_mask[:, actual_packed_length:].any()

    padded_length = ((packed_length + 127) // 128) * 128
    expected_padded_mask = torch.zeros(
        (padded_length, padded_length),
        dtype=torch.bool,
    )
    expected_padded_mask[:packed_length, :packed_length] = expected_element_mask
    expected_computed_blocks = (
        expected_padded_mask.view(
            padded_length // 128,
            128,
            padded_length // 128,
            128,
        )
        .permute(0, 2, 1, 3)
        .any(dim=(-2, -1))
    )
    torch.testing.assert_close(
        block_mask.to_dense()[0, 0].bool(),
        expected_computed_blocks,
    )
    assert block_mask.seq_lengths == (packed_length, packed_length)
    assert block_mask.BLOCK_SIZE == (128, 128)


@pytest.mark.parametrize(
    ("packed_length_bucket", "expected_kernel_tokens"),
    [(64, 192), (32, 160)],
)
def test_sub_block_bucket_rounding_and_stats_are_cpu_executable(
    monkeypatch,
    packed_length_bucket,
    expected_kernel_tokens,
):
    sequence_length = 90
    recompute_start = 35
    actual_packed_tokens = sequence_length + sequence_length - recompute_start
    config = Qwen2Config(
        vocab_size=47,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
        attention_dropout=0.0,
        use_cache=False,
    )
    config._attn_implementation = "sdpa"
    backbone = Qwen2Model(config).eval()
    captured = {}

    def fake_forward(*, input_ids, attention_mask, position_ids, **kwargs):
        captured["packed_length"] = input_ids.shape[1]
        captured["block_mask"] = attention_mask["full_attention"]
        hidden = torch.arange(
            input_ids.shape[1],
            dtype=torch.float32,
        ).view(1, -1, 1)
        return SimpleNamespace(last_hidden_state=hidden.expand(-1, -1, config.hidden_size))

    monkeypatch.setattr(backbone, "forward", fake_forward)
    input_ids = torch.arange(sequence_length).remainder(config.vocab_size).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    masked_attention_mask = attention_mask.clone()
    masked_attention_mask[0, recompute_start] = 0

    full_hidden, masked_hidden, stats = qwen2_packed_flex_cpr(
        backbone,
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
    assert full_hidden.shape == (1, sequence_length, config.hidden_size)
    assert masked_hidden.shape == full_hidden.shape
    torch.testing.assert_close(
        masked_hidden[0, :recompute_start, 0],
        torch.arange(recompute_start, dtype=torch.float32),
    )
    torch.testing.assert_close(
        masked_hidden[0, recompute_start:, 0],
        torch.arange(
            sequence_length,
            actual_packed_tokens,
            dtype=torch.float32,
        ),
    )
    assert stats["actual_packed_tokens"] == actual_packed_tokens
    assert stats["kernel_packed_tokens"] == expected_kernel_tokens
    assert stats["packed_padding_tokens"] == expected_kernel_tokens - actual_packed_tokens
    assert stats["flex_block_size"] == 128
    assert stats["packed_length_bucket"] == packed_length_bucket
    assert backbone.config._attn_implementation == "sdpa"


def test_packed_flex_cpr_no_mask_reuses_full_tensor_and_reports_no_filler():
    model = _tiny_cpu_model()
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
    assert stats["recomputed_tokens"] == 0
    assert stats["reused_tokens"] == 7
    assert stats["reuse_fraction"] == 1.0
    assert stats["actual_packed_tokens"] == 7
    assert stats["kernel_packed_tokens"] == 7
    assert stats["packed_padding_tokens"] == 0
