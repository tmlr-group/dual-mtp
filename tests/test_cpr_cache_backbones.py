"""Cache CPR matches full forwards and propagates prefix gradients."""
import copy
from types import SimpleNamespace

from peft import LoraConfig, TaskType, get_peft_model
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from dualmtp.models.model import DualMTPModel
from test_cpr_hidden_states import _inputs, _dual_ce_loss, _parameter_gradients


@pytest.mark.parametrize('family', ['llama', 'qwen2'])
@pytest.mark.parametrize('attention', ['eager', 'sdpa'])
@pytest.mark.parametrize('lora', [False, True])
@pytest.mark.parametrize('pattern', ['mixed', 'no_mask', 'all_mask', 'padding'])
@pytest.mark.parametrize('bucket', [1, 4])
def test_cache_hidden_loss_and_gradients(family, attention, lora, pattern, bucket):
    torch.manual_seed(11)
    config_class, model_class = (LlamaConfig, LlamaForCausalLM) if family == 'llama' else (Qwen2Config, Qwen2ForCausalLM)
    config = config_class(vocab_size=43, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=32, attention_dropout=0., use_cache=False,
        tie_word_embeddings=False)
    config._attn_implementation = attention
    base = model_class(config)
    if lora:
        base = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM,
            r=4, lora_alpha=8, lora_dropout=0.,
            target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
        for name, parameter in base.named_parameters():
            if 'lora_B' in name:
                torch.nn.init.normal_(parameter, std=.02)
    reference = DualMTPModel(base, SimpleNamespace(head_num=0)).float().train()
    reused = copy.deepcopy(reference)
    tokens, full_mask, masked_mask = _inputs()
    if pattern == 'no_mask':
        masked_mask = full_mask.clone()
    elif pattern == 'all_mask':
        masked_mask.zero_()
    elif pattern == 'padding':
        full_mask[0, :2] = masked_mask[0, :2] = 0
        full_mask[1, -2:] = masked_mask[1, -2:] = 0
    full = reference.get_hidden_states(tokens, full_mask)
    masked = reference.get_hidden_states(tokens, masked_mask)
    ref_loss = _dual_ce_loss(reference, full, masked, tokens)
    ref_grads = _parameter_gradients(reference, ref_loss)
    cpr_full, cpr_masked, stats = reused.get_dual_hidden_states_cpr(tokens, full_mask, masked_mask, bucket)
    torch.testing.assert_close(cpr_full, full, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(cpr_masked, masked, rtol=2e-5, atol=2e-5)
    loss = _dual_ce_loss(reused, cpr_full, cpr_masked, tokens)
    gradients = _parameter_gradients(reused, loss)
    torch.testing.assert_close(loss, ref_loss, rtol=2e-5, atol=2e-5)
    for name in gradients:
        torch.testing.assert_close(gradients[name], ref_grads[name], rtol=3e-4, atol=2e-5, msg=name)
    assert stats['prefix_lengths'] == ([10,10,10] if pattern == 'no_mask' else [0,0,0] if pattern == 'all_mask' else [3,6,10])
    if pattern == 'padding':
        assert stats['recompute_start_positions'][0] == 0
