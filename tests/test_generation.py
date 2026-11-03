"""Token budgets, block-boundary stopping and generation records."""
from types import SimpleNamespace

import pytest
import torch

from dualmtp.eval_math import MathGenerationModel
from dualmtp.eval_glue import GLUEGenerationModel


class Encoded(SimpleNamespace):
    def to(self, device):
        return self


class Tokenizer:
    eos_token_id = 2

    def __call__(self, *args, **kwargs):
        return Encoded(input_ids=torch.tensor([[0]]))

    def decode(self, token_ids, **kwargs):
        return ' '.join(map(str, token_ids))


class Cache:
    def get_seq_length(self):
        return 100

    def crop(self, length):
        pass


class Backbone:
    def __init__(self, first_eos):
        self.first_eos = first_eos
        self.calls = 0

    def __call__(self, input_ids, **kwargs):
        self.calls += 1
        logits = torch.full((*input_ids.shape, 6), -10.)
        logits[..., 1] = 2.
        logits[..., 2] = 1.  # EOS can also pass the top-5 rule.
        if self.calls == 1 and self.first_eos:
            logits[..., 2] = 10.
        return SimpleNamespace(last_hidden_state=logits, past_key_values=Cache())


class Head:
    def __init__(self, token_id):
        self.token_id = token_id

    def __call__(self, hidden):
        logits = torch.full_like(hidden, -10.)
        logits[..., self.token_id] = 10.
        return logits


def generator(task='math', *, first_eos=False, drafts=(1, 1, 1)):
    cls = MathGenerationModel if task == "math" else GLUEGenerationModel
    model = cls.__new__(cls)
    model.device = 'cpu'
    model.residual_lmhead = False
    model.early_stop_patterns = []
    model.dualmtp_heads = [Head(token) for token in drafts]
    model.base_model = SimpleNamespace(model=Backbone(first_eos), lm_head=lambda hidden: hidden)
    model.tokenizer = Tokenizer()
    model.prepare_prompt = lambda question: question
    return model


GENERATORS = ['generate_ntp', 'generate_mtp']


@pytest.mark.parametrize('function', GENERATORS)
@pytest.mark.parametrize('limit', [1, 2, 5])
def test_generation_enforces_token_limit(function, limit):
    result = getattr(generator(), function)('prompt', limit, temperature=0)
    assert result['tokens'] == limit
    assert result['text'].split() == ['1'] * limit
    assert result['token_ids'] == [1] * limit
    assert result['prompt'] == 'prompt'
    assert result['prompt_token_ids'] == [0]
    assert len(result['rng_state_sha256']['torch_cpu']) == 64


@pytest.mark.parametrize('function', GENERATORS[1:])
def test_rejected_drafts_do_not_consume_output_budget(function):
    result = getattr(generator(drafts=(5, 5, 5)), function)('prompt', 5, temperature=0)
    assert result['text'].split() == ['1'] * 5
    assert result['draft_accepted'] == 0


@pytest.mark.parametrize('function', GENERATORS)
@pytest.mark.parametrize('first_eos', [False, True])
def test_glue_token_budget_and_block_end_stopping(function, first_eos):
    result = getattr(generator('glue', first_eos=first_eos), function)('prompt', 2, temperature=0)
    count = 2
    assert result['tokens'] == count
    assert result['text'].split() == (['2'] if first_eos else ['1']) + ['1'] * (count - 1)


@pytest.mark.parametrize('function', GENERATORS)
def test_nonpositive_generation_budget_is_rejected(function):
    with pytest.raises(ValueError, match='positive'):
        getattr(generator(), function)('prompt', 0)


@pytest.mark.parametrize('function', GENERATORS[:2])
@pytest.mark.parametrize('limit', [1, 2, 3, 4, 5, 2048])
def test_math_caps_original_ids(function, limit):
    result = getattr(generator(), function)('prompt', limit, temperature=0)
    assert result['tokens'] == len(result['token_ids']) == limit


@pytest.mark.parametrize('function', GENERATORS[:2])
def test_math_retains_first_block_eos_behavior(function):
    # EOS is checked at block ends; the initial sampled token is a block prefix.
    result = getattr(generator(first_eos=True), function)('prompt', 5, temperature=0)
    assert result['token_ids'] == [2, 1, 1, 1, 1]


def test_math_checks_only_the_last_accepted_token_for_eos():
    result = generator(drafts=(2, 1, 1)).generate_mtp('prompt', 5, temperature=0)
    assert result['token_ids'] == [1, 2, 1, 1, 1]
    result = generator(drafts=(1, 1, 2)).generate_mtp('prompt', 8, temperature=0)
    assert result['token_ids'] == [1, 1, 1, 2]


@pytest.mark.parametrize('function', GENERATORS)
def test_math_budget_upper_limit(function):
    with pytest.raises(ValueError, match='2048'):
        getattr(generator(), function)('prompt', 2049)


@pytest.mark.parametrize('function', GENERATORS)
@pytest.mark.parametrize('limit', [1, 3, 5, 15, 16])
@pytest.mark.parametrize('drafts', [(1, 1, 1), (5, 5, 5)])
def test_glue_caps_accepted_tokens_and_retains_the_output_prefix(function, limit, drafts):
    reference = generator('glue', drafts=drafts)
    reference._should_stop_generation = lambda ids, cap, **kwargs: False
    full = getattr(reference, function)('prompt', 16, temperature=0)
    result = getattr(generator('glue', drafts=drafts), function)('prompt', limit, temperature=0)
    assert result['tokens'] == len(result['token_ids']) == limit
    assert result['token_ids'] == full['token_ids'][:limit]


@pytest.mark.parametrize('function', GENERATORS)
def test_glue_budget_upper_limit(function):
    with pytest.raises(ValueError, match='16'):
        getattr(generator('glue'), function)('prompt', 17)
