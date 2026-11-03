"""Offline regression tests for causal-prefix reuse (CPR) training forwards."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from dualmtp.models.model import DualMTPModel


def _tiny_model(seed: int = 7) -> DualMTPModel:
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=43,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    base_model = Qwen2ForCausalLM(config)
    wrapper_config = SimpleNamespace(head_num=0)
    return DualMTPModel(base_model, wrapper_config).float()


def _tiny_lora_model(seed: int = 11) -> DualMTPModel:
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=43,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    base_model = Qwen2ForCausalLM(config)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
    )
    peft_model = get_peft_model(base_model, lora_config)
    # PEFT initializes lora_B to zero. A nonzero in-training state makes both
    # factors affect the forward and gives the regression test stronger coverage.
    for name, parameter in peft_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, mean=0.0, std=0.02)

    wrapper_config = SimpleNamespace(head_num=0)
    return DualMTPModel(peft_model, wrapper_config).float()


def _inputs():
    input_ids = torch.tensor(
        [
            [3, 5, 8, 13, 21, 34, 2, 7, 11, 16],
            [4, 6, 9, 14, 22, 35, 3, 8, 12, 17],
            [5, 7, 10, 15, 23, 36, 4, 9, 13, 18],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(input_ids)
    masked_attention_mask = attention_mask.clone()
    masked_attention_mask[0, [3, 7]] = 0
    masked_attention_mask[1, [6, 8]] = 0
    # Row 2 intentionally has no additional mask.
    return input_ids, attention_mask, masked_attention_mask


def _dual_ce_loss(model, full_hidden, masked_hidden, labels):
    lm_head = model.base_model.get_output_embeddings()
    full_logits = lm_head(full_hidden)[:, :-1].contiguous()
    masked_logits = lm_head(masked_hidden)[:, :-1].contiguous()
    targets = labels[:, 1:].contiguous()
    full_loss = F.cross_entropy(full_logits.view(-1, full_logits.shape[-1]), targets.view(-1))
    masked_loss = F.cross_entropy(masked_logits.view(-1, masked_logits.shape[-1]), targets.view(-1))
    return 0.7 * full_loss + 1.3 * masked_loss


def _parameter_gradients(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    gradients = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        assert parameter.grad is not None, f"{name} did not receive a gradient"
        gradients[name] = parameter.grad.detach().clone()
    return gradients


def test_cpr_hidden_matches_two_complete_forwards_without_dropout():
    model = _tiny_model().eval()
    input_ids, attention_mask, masked_attention_mask = _inputs()

    with torch.no_grad():
        reference_full = model.get_hidden_states(input_ids, attention_mask)
        reference_masked = model.get_hidden_states(input_ids, masked_attention_mask)
        cpr_full, cpr_masked, stats = model.get_dual_hidden_states_cpr(
            input_ids,
            attention_mask,
            masked_attention_mask,
            prefix_bucket_size=1,
        )

    torch.testing.assert_close(cpr_full, reference_full, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(cpr_masked, reference_masked, rtol=2e-5, atol=2e-5)
    assert stats["prefix_lengths"] == [3, 6, input_ids.shape[1]]
    assert stats["recompute_start_positions"] == [3, 6, input_ids.shape[1]]


def test_cpr_full_and_masked_loss_matches_all_parameter_gradients():
    reference_model = _tiny_model().train()
    cpr_model = copy.deepcopy(reference_model).train()
    input_ids, attention_mask, masked_attention_mask = _inputs()

    reference_full = reference_model.get_hidden_states(input_ids, attention_mask)
    reference_masked = reference_model.get_hidden_states(input_ids, masked_attention_mask)
    reference_loss = _dual_ce_loss(reference_model, reference_full, reference_masked, input_ids)
    reference_gradients = _parameter_gradients(reference_model, reference_loss)

    cpr_full, cpr_masked, _ = cpr_model.get_dual_hidden_states_cpr(
        input_ids,
        attention_mask,
        masked_attention_mask,
        prefix_bucket_size=1,
    )
    cpr_loss = _dual_ce_loss(cpr_model, cpr_full, cpr_masked, input_ids)
    cpr_gradients = _parameter_gradients(cpr_model, cpr_loss)

    torch.testing.assert_close(cpr_loss.detach(), reference_loss.detach(), rtol=2e-5, atol=2e-5)
    assert cpr_gradients.keys() == reference_gradients.keys()
    for name in reference_gradients:
        torch.testing.assert_close(
            cpr_gradients[name],
            reference_gradients[name],
            rtol=3e-4,
            atol=3e-5,
            msg=lambda message, name=name: f"gradient mismatch for {name}: {message}",
        )


def test_cpr_matches_all_trainable_peft_lora_gradients():
    reference_model = _tiny_lora_model().train()
    cpr_model = copy.deepcopy(reference_model).train()
    input_ids, attention_mask, masked_attention_mask = _inputs()

    reference_full = reference_model.get_hidden_states(input_ids, attention_mask)
    reference_masked = reference_model.get_hidden_states(input_ids, masked_attention_mask)
    reference_loss = _dual_ce_loss(reference_model, reference_full, reference_masked, input_ids)
    reference_gradients = _parameter_gradients(reference_model, reference_loss)

    cpr_full, cpr_masked, _ = cpr_model.get_dual_hidden_states_cpr(
        input_ids,
        attention_mask,
        masked_attention_mask,
        prefix_bucket_size=1,
    )
    cpr_loss = _dual_ce_loss(cpr_model, cpr_full, cpr_masked, input_ids)
    cpr_gradients = _parameter_gradients(cpr_model, cpr_loss)

    assert reference_gradients
    assert all("lora_" in name for name in reference_gradients)
    assert cpr_gradients.keys() == reference_gradients.keys()
    for name in reference_gradients:
        torch.testing.assert_close(
            cpr_gradients[name],
            reference_gradients[name],
            rtol=5e-4,
            atol=1e-7,
            msg=lambda message, name=name: f"LoRA gradient mismatch for {name}: {message}",
        )


def test_cpr_batch_boundaries_bucketing_and_stats():
    model = _tiny_model().eval()
    batch_size, sequence_length, bucket_size = 5, 10, 4
    input_ids = (
        torch.arange(2, 2 + batch_size * sequence_length, dtype=torch.long).reshape(
            batch_size, sequence_length
        )
        % model.config.vocab_size
    )
    attention_mask = torch.ones_like(input_ids)
    masked_attention_mask = attention_mask.clone()

    masked_attention_mask[0, 3] = 0  # p=3 -> q=0
    masked_attention_mask[1, 4] = 0  # p=4 -> q=4 (exact bucket boundary)
    # Row 2 has no additional mask: p=q=S.
    masked_attention_mask[3, 0] = 0  # First-position mask: p=q=0.
    masked_attention_mask[4, 7] = 0  # p=7 -> q=4

    with torch.no_grad():
        reference_full = model.get_hidden_states(input_ids, attention_mask)
        reference_masked = model.get_hidden_states(input_ids, masked_attention_mask)
        cpr_full, cpr_masked, stats = model.get_dual_hidden_states_cpr(
            input_ids,
            attention_mask,
            masked_attention_mask,
            prefix_bucket_size=bucket_size,
        )

    torch.testing.assert_close(cpr_full, reference_full, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(cpr_masked, reference_masked, rtol=2e-5, atol=2e-5)

    assert stats["prefix_lengths"] == [3, 4, 10, 0, 7]
    assert stats["recompute_start_positions"] == [0, 4, 10, 0, 4]
    assert stats["recomputed_tokens"] == 32
    assert stats["full_tokens"] == batch_size * sequence_length
    assert stats["reuse_fraction"] == 1.0 - 32 / (batch_size * sequence_length)
    json.dumps(stats)  # Stats must remain suitable for experiment JSON logs.
