"""Dropout-free CPR loss/gradient equivalence and runtime selection."""

from __future__ import annotations

import copy

import pytest
import torch
from torch.nn import CrossEntropyLoss
from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2Config,
                          Qwen2ForCausalLM, TrainingArguments)
from types import SimpleNamespace

from dualmtp.data import ParquetDataset
from dualmtp.models.model import DualMTPModel
from dualmtp.train_mtp import (MTPTrainer, _compute_cpr_reused_head_losses)


def _tiny_qwen2_dualmtp(seed=19, **config_overrides):
    torch.manual_seed(seed)
    model_config = Qwen2Config(
        vocab_size=47,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=False,
    )
    model_config._attn_implementation = "eager"
    for key, value in config_overrides.items():
        setattr(model_config, key, value)
    base_model = Qwen2ForCausalLM(model_config)
    head_config = SimpleNamespace(
        rank=7,
    )
    wrapper_config = SimpleNamespace(
        head_num=2, head_config=head_config,
    )
    return DualMTPModel(base_model, wrapper_config)


def _tiny_llama_dualmtp(seed=23):
    torch.manual_seed(seed)
    model_config = LlamaConfig(
        vocab_size=41, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=64, attention_dropout=0.0,
    )
    model_config._attn_implementation = "eager"
    base_model = LlamaForCausalLM(model_config)
    head_config = SimpleNamespace(
        rank=7,
    )
    wrapper_config = SimpleNamespace(
        head_num=2, head_config=head_config,
    )
    return DualMTPModel(base_model, wrapper_config)


def _make_trainer(model, tmp_path, *, cpr, backend="cache", mode="dual-mtp"):
    # These equivalence cases construct CPU inputs and CPU reference tensors;
    # keep Trainer from moving only the model when a CUDA device is available.
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True,
                             report_to=[], disable_tqdm=True)
    trainer = MTPTrainer(
        model=model, args=args, ablation_mode=mode,
        causal_prefix_reuse_enabled=cpr, cpr_backend=backend,
        mask_warmup_lambda=1.0,
        unmask_loss_weight=0.7, mask_loss_weight=0.3,
        sa_initial_rate=0.25, sa_final_rate=0.25,
    )
    logs = []
    trainer.log = logs.append
    return trainer, logs


def _dual_inputs(batch=1, seed=5):
    torch.manual_seed(seed)
    input_ids = torch.randint(3, 40, (batch, 12))
    labels = input_ids.clone()
    labels[:, :2] = -100
    attention = torch.ones_like(input_ids)
    if batch > 1:  # pad tail of the second row so prefixes differ
        attention[1, 9:] = 0
        labels[1, 9:] = -100
    return dict(input_ids=input_ids, attention_mask=attention, labels=labels)


def _fixed_rate(trainer, rate=0.25):
    trainer._get_mask_rate = lambda: rate


@pytest.mark.parametrize('model_factory', [_tiny_qwen2_dualmtp, _tiny_llama_dualmtp])
def test_cpr_on_matches_reference_dual_forward_b1(tmp_path, model_factory):
    """B=1 with one recompute boundary: the fused shared-prefix head path."""
    reference = model_factory().float().train()
    reused = copy.deepcopy(reference).train()
    inputs = _dual_inputs(batch=1)

    trainer_off, _ = _make_trainer(reference, tmp_path, cpr=False)
    trainer_on, logs = _make_trainer(reused, tmp_path, cpr=True)
    assert trainer_on.cpr_enabled, "CPR must stay active on the cache backend"
    _fixed_rate(trainer_off)
    _fixed_rate(trainer_on)

    torch.manual_seed(11)
    loss_off = trainer_off.compute_loss(reference, inputs)
    torch.manual_seed(11)
    loss_on = trainer_on.compute_loss(reused, inputs)

    assert any(entry.get("cpr_head_prefix_reuse_active") == 1.0 for entry in logs), \
        "the packed shared-prefix head path must be exercised at B=1"
    torch.testing.assert_close(loss_on, loss_off)
    loss_on.backward()
    loss_off.backward()
    for name, param in reused.named_parameters():
        reference_grad = dict(reference.named_parameters())[name].grad
        if reference_grad is None:
            assert param.grad is None
        else:
            torch.testing.assert_close(param.grad, reference_grad)


@pytest.mark.parametrize('model_factory', [_tiny_qwen2_dualmtp, _tiny_llama_dualmtp])
def test_cpr_on_matches_reference_dual_forward_mixed_batch(tmp_path, model_factory):
    """B=2 with row-dependent prefixes: heads fall back to separate evaluation."""
    reference = model_factory(seed=29).float().train()
    reused = copy.deepcopy(reference).train()
    inputs = _dual_inputs(batch=2)

    trainer_off, _ = _make_trainer(reference, tmp_path, cpr=False)
    trainer_on, logs = _make_trainer(reused, tmp_path, cpr=True)
    _fixed_rate(trainer_off)
    _fixed_rate(trainer_on)

    torch.manual_seed(13)
    loss_off = trainer_off.compute_loss(reference, inputs)
    torch.manual_seed(13)
    loss_on = trainer_on.compute_loss(reused, inputs)

    assert any(entry.get("cpr_head_prefix_reuse_active") == 0.0 for entry in logs), \
        "mixed recompute boundaries must disable the fused head path"
    torch.testing.assert_close(loss_on, loss_off)
    loss_on.backward()
    loss_off.backward()
    for name, param in reused.named_parameters():
        reference_grad = dict(reference.named_parameters())[name].grad
        if reference_grad is None:
            assert param.grad is None
        else:
            torch.testing.assert_close(param.grad, reference_grad)


def test_cpr_zero_mask_rate_uses_single_full_forward(tmp_path):
    model = _tiny_qwen2_dualmtp(seed=7).float().train()
    reference = copy.deepcopy(model).train()
    inputs = _dual_inputs(batch=1)

    trainer_on, logs = _make_trainer(model, tmp_path, cpr=True)
    _fixed_rate(trainer_on, rate=0.0)
    torch.manual_seed(3)
    loss_on = trainer_on.compute_loss(model, inputs)

    hidden = reference.get_hidden_states(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    loss_fn = CrossEntropyLoss(ignore_index=-100)
    expected = torch.tensor(0.0)
    for index in range(len(reference.dualmtp_heads)):
        logits = reference.apply_head(hidden, head_index=index + 1)
        expected = expected + loss_fn(
            logits[:, :-(index + 2)].reshape(-1, logits.shape[-1]),
            inputs["labels"][:, index + 2:].reshape(-1),
        )
    expected = 0.7 * expected
    torch.testing.assert_close(loss_on, expected)
    assert not any("cpr_reuse_fraction" in entry for entry in logs), \
        "a zero mask rate must skip the dual-view call entirely"


def test_masked_only_matches_single_masked_forward(tmp_path):
    model = _tiny_qwen2_dualmtp().float().train()
    reference = copy.deepcopy(model).train()
    inputs = _dual_inputs(batch=1)

    trainer, _ = _make_trainer(model, tmp_path, cpr=True, mode="masked-only")
    assert not trainer.cpr_enabled, "CPR must downgrade outside dual-mtp mode"
    _fixed_rate(trainer)
    tokens = inputs["input_ids"]
    labels = inputs["labels"]
    attention = inputs["attention_mask"]
    torch.manual_seed(7)
    masked_attention = attention.masked_fill(torch.rand(attention.shape) < 0.25, 0)
    hidden = reference.get_hidden_states(input_ids=tokens, attention_mask=masked_attention)
    expected = torch.tensor(0.0)
    for index in range(len(reference.dualmtp_heads)):
        logits = reference.apply_head(hidden, head_index=index + 1)
        expected = expected + CrossEntropyLoss(ignore_index=-100)(
            logits[:, :-(index + 2)].reshape(-1, logits.shape[-1]),
            labels[:, index + 2:].reshape(-1),
        )
    expected = 1.0 * 0.3 * expected  # warmup=1 via mask_warmup_lambda
    torch.manual_seed(7)
    actual = trainer.compute_loss(model, inputs)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for name, param in model.named_parameters():
        reference_gradient = dict(reference.named_parameters())[name].grad
        if reference_gradient is None:
            assert param.grad is None
        else:
            torch.testing.assert_close(param.grad, reference_gradient)


def test_cpr_reused_head_losses_match_two_branch_loss_and_all_gradients():
    reference_model = _tiny_qwen2_dualmtp(seed=31).float().train()
    reused_model = copy.deepcopy(reference_model).train()
    sequence_length, prefix_length, hidden_size = 10, 4, 32

    torch.manual_seed(37)
    reference_prefix = torch.randn(1, prefix_length, hidden_size, requires_grad=True)
    reference_full_suffix = torch.randn(
        1, sequence_length - prefix_length, hidden_size, requires_grad=True)
    reference_masked_suffix = torch.randn(
        1, sequence_length - prefix_length, hidden_size, requires_grad=True)
    reused_prefix = reference_prefix.detach().clone().requires_grad_(True)
    reused_full_suffix = reference_full_suffix.detach().clone().requires_grad_(True)
    reused_masked_suffix = reference_masked_suffix.detach().clone().requires_grad_(True)

    reference_full = torch.cat((reference_prefix, reference_full_suffix), dim=1)
    reference_masked = torch.cat((reference_prefix, reference_masked_suffix), dim=1)
    reused_full = torch.cat((reused_prefix, reused_full_suffix), dim=1)
    reused_masked = torch.cat((reused_prefix, reused_masked_suffix), dim=1)
    labels = torch.tensor([[3, 5, -100, 13, 21, 34, 2, -100, 11, 16]])
    loss_fn = CrossEntropyLoss(ignore_index=-100)

    reference_unmask_loss = reference_full.new_zeros(())
    reference_mask_loss = reference_full.new_zeros(())
    reference_per_head_unmask = []
    reference_per_head_mask = []
    for head_offset in range(len(reference_model.dualmtp_heads)):
        shift = 2 + head_offset
        full_logits = reference_model.apply_head(reference_full, head_index=head_offset + 1)
        masked_logits = reference_model.apply_head(reference_masked, head_index=head_offset + 1)
        targets = labels[:, shift:].reshape(-1)
        head_unmask_loss = loss_fn(
            full_logits[:, :-shift].reshape(-1, full_logits.shape[-1]), targets)
        head_mask_loss = loss_fn(
            masked_logits[:, :-shift].reshape(-1, masked_logits.shape[-1]), targets)
        reference_unmask_loss = reference_unmask_loss + head_unmask_loss
        reference_mask_loss = reference_mask_loss + head_mask_loss
        reference_per_head_unmask.append(head_unmask_loss)
        reference_per_head_mask.append(head_mask_loss)

    (reused_unmask_loss, reused_mask_loss, reused_per_head_unmask,
     reused_per_head_mask, stats) = _compute_cpr_reused_head_losses(
        reused_model, reused_full, reused_masked, labels, prefix_length)

    torch.testing.assert_close(reused_unmask_loss, reference_unmask_loss)
    torch.testing.assert_close(reused_mask_loss, reference_mask_loss)
    for reused_value, reference_value in zip(reused_per_head_unmask, reference_per_head_unmask):
        torch.testing.assert_close(reused_value, reference_value)
    for reused_value, reference_value in zip(reused_per_head_mask, reference_per_head_mask):
        torch.testing.assert_close(reused_value, reference_value)
    assert stats["token_ratio"] < 1.0, "the packed path must evaluate fewer tokens"

    (reference_unmask_loss + reference_mask_loss).backward()
    (reused_unmask_loss + reused_mask_loss).backward()
    for name, param in reused_model.named_parameters():
        torch.testing.assert_close(
            param.grad, dict(reference_model.named_parameters())[name].grad)
    torch.testing.assert_close(reused_prefix.grad, reference_prefix.grad)
    torch.testing.assert_close(reused_full_suffix.grad, reference_full_suffix.grad)
    torch.testing.assert_close(reused_masked_suffix.grad, reference_masked_suffix.grad)


def test_cpr_downgrades_for_unsupported_backbone_or_flags(tmp_path, capsys):
    # An unrecognized architecture must not enter the cache path.
    unknown = _tiny_qwen2_dualmtp().float().train()
    unknown.config.model_type = 'unsupported'
    trainer, _ = _make_trainer(unknown, tmp_path, cpr=True, backend="cache")
    assert trainer.cpr_enabled is False
    assert "model_type" in capsys.readouterr().out

    # Flex requires per_device_train_batch_size=1.
    qwen = _tiny_qwen2_dualmtp().float().train()
    args = TrainingArguments(
        output_dir=str(tmp_path), report_to=[], disable_tqdm=True,
        per_device_train_batch_size=2)
    trainer = MTPTrainer(
        model=qwen, args=args, ablation_mode="dual-mtp",
        causal_prefix_reuse_enabled=True, cpr_backend="flex")
    assert trainer.cpr_enabled is False

    # Explicit gradient checkpointing conflicts with differentiable KV reuse.
    args = TrainingArguments(
        output_dir=str(tmp_path), report_to=[], disable_tqdm=True,
        gradient_checkpointing=True)
    trainer = MTPTrainer(
        model=_tiny_qwen2_dualmtp(seed=3).float().train(), args=args,
        ablation_mode="dual-mtp",
        causal_prefix_reuse_enabled=True, cpr_backend="cache")
    assert trainer.cpr_enabled is False

    # Pathwise CPR refuses silently-different dropout realisations; backbone
    # dropout is functional on modern Transformers, so detection reads the
    # model config (plus any instantiated dropout modules).
    torch.manual_seed(4)
    noisy_config = Qwen2Config(
        vocab_size=47, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        attention_dropout=0.1, use_cache=False, tie_word_embeddings=False)
    noisy_config._attn_implementation = "eager"
    noisy = DualMTPModel(
        Qwen2ForCausalLM(noisy_config),
        SimpleNamespace(
            head_num=2,
            head_config=SimpleNamespace(rank=7))).float().train()
    trainer = MTPTrainer(
        model=noisy, args=TrainingArguments(output_dir=str(tmp_path), report_to=[]),
        ablation_mode="dual-mtp", causal_prefix_reuse_enabled=True,
        cpr_backend="cache", cpr_gradient_equivalence="pathwise")
    assert trainer.cpr_enabled is False


@pytest.mark.parametrize(('backend', 'overrides', 'reason'), [
    ('flex', {'attention_dropout': .1}, 'attention_dropout=0'),
    ('flex', {}, 'requires CUDA'),
    ('cache', {'use_sliding_window': True, 'sliding_window': 4,
               'layer_types': ['sliding_attention', 'sliding_attention']}, 'sliding-window'),
])
def test_unsupported_cpr_settings_run_the_reference_path(tmp_path, backend, overrides, reason):
    model = _tiny_qwen2_dualmtp(**overrides).float().train()
    reference = copy.deepcopy(model)
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[],
                             per_device_train_batch_size=1)
    trainer = MTPTrainer(model=model, args=args, causal_prefix_reuse_enabled=True,
        cpr_backend=backend, cpr_gradient_equivalence='expectation', mask_warmup_lambda=1.)
    baseline = MTPTrainer(model=reference, args=args, mask_warmup_lambda=1.)
    assert trainer.cpr_enabled is False
    assert reason in trainer.cpr_fallback_reason
    inputs = _dual_inputs()
    torch.manual_seed(11)
    actual = trainer.compute_loss(model, inputs)
    actual.backward()
    torch.manual_seed(11)
    expected = baseline.compute_loss(reference, inputs)
    expected.backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, dict(reference.named_parameters())[name].grad,
                                   rtol=0, atol=0)


@pytest.mark.parametrize('rows', [[], [{'unrecognized': 'do not train on this'}]])
def test_parquet_dataset_rejects_unknown_columns(tmp_path, rows):
    import pandas as pd
    path = tmp_path / 'bad.parquet'
    pd.DataFrame(rows, columns=['unrecognized']).to_parquet(path)
    with pytest.raises(ValueError, match='Unsupported training columns: unrecognized'):
        ParquetDataset(path, tokenizer=None, max_length=16)
