"""Check tokens, cache updates and RNG against a reference decoder."""
import copy

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from capped_reference import generate_mtp as reference
from test_generation import generator


@pytest.mark.parametrize('seed', [42, 123, 456])
@pytest.mark.parametrize('limit', [1, 2, 3, 4, 5, 128, 2048])
@pytest.mark.parametrize('drafts', [(1, 1, 1), (1, 5, 1), (2, 1, 1)])
def test_tokens_statistics_and_rng_match_reference_decoder(seed, limit, drafts):
    reference_model = generator(drafts=drafts)
    model_under_test = generator(drafts=drafts)
    expected = reference(reference_model, 'question', limit, seed, .7)
    expected_rng = torch.get_rng_state().clone()
    actual = model_under_test.generate_mtp('question', limit, seed, .7)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    for key in ('token_ids', 'text', 'tokens', 'total_iterations', 'avg_tokens_per_iter',
                'draft_proposed', 'draft_accepted', 'acceptance_rate'):
        assert actual[key] == expected[key], key


@pytest.mark.parametrize('seed', [42, 123, 456])
def test_real_tiny_transformer_cache_and_rng_match(seed):
    torch.manual_seed(12)
    reference_model = generator(drafts=(1, 3, 4))
    reference_model.base_model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=6, hidden_size=12, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
        bos_token_id=0, eos_token_id=2)).eval()
    reference_model.dualmtp_heads = [torch.nn.Linear(12, 6, bias=False).eval() for _ in range(3)]
    model_under_test = copy.deepcopy(reference_model)
    expected = reference(reference_model, 'question', 128, seed, .7)
    state = torch.get_rng_state().clone()
    actual = model_under_test.generate_mtp('question', 128, seed, .7)
    assert actual['token_ids'] == expected['token_ids']
    assert actual['text'] == expected['text']
    assert actual['draft_proposed'] == expected['draft_proposed']
    assert actual['draft_accepted'] == expected['draft_accepted']
    assert torch.equal(state, torch.get_rng_state())
