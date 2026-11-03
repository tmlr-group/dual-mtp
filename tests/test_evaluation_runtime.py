"""Task prompts, stopping defaults, device selection and repeated log setup."""
import json
import logging
from types import SimpleNamespace

import pytest

from dualmtp import evaluation_runtime as runtime
from dualmtp.eval_glue import GLUEGenerationModel
from dualmtp.eval_math import MathGenerationModel
from dualmtp.generation import GenerationModel


@pytest.mark.parametrize('model_class, suffix, budget, patterns', [
    (MathGenerationModel, r" Let's think step by step and output the final answer within \\boxed{}.",
     'generated_tokens', [r'\\boxed\{[^}]+\}', r'####']),
    (GLUEGenerationModel, '', 'generated_tokens', []),
])
def test_task_prompts_and_stopping_defaults(monkeypatch, model_class, suffix, budget, patterns):
    class Tokenizer:
        def __len__(self):
            return 3

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            return json.dumps(messages)

    base = SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(weight=SimpleNamespace(shape=(3, 4))))
    monkeypatch.setattr(GenerationModel, '_load_model', lambda self, path: setattr(self, 'base_model', base))
    monkeypatch.setattr(GenerationModel, '_load_tokenizer', lambda self, path: setattr(self, 'tokenizer', Tokenizer()))
    model = model_class('offline', device='cpu')
    assert json.loads(model.prepare_prompt('Question?')) == [{'role': 'user', 'content': 'Question?'+suffix}]
    assert model.budget_unit == budget
    assert model.early_stop_patterns == patterns
    model.early_stop_patterns.append('custom')
    assert model_class('offline', device='cpu').early_stop_patterns == patterns
    assert model_class('offline', device='cpu', early_stop_patterns=[]).early_stop_patterns == []
    assert model_class('offline', device='cpu', early_stop_patterns=['DONE']).early_stop_patterns == ['DONE']


@pytest.mark.parametrize('registered, npu, cuda, expected', [
    (False, False, False, 'cpu'), (False, False, True, 'cuda'),
    (True, False, False, 'cpu'), (True, False, True, 'cuda'),
    (True, True, False, 'npu'), (True, True, True, 'npu'),
])
@pytest.mark.parametrize('index', [None, 2])
def test_device_operations(monkeypatch, registered, npu, cuda, expected, index):
    calls = []
    monkeypatch.setattr(runtime, 'TORCH_NPU_AVAILABLE', registered)
    monkeypatch.setattr(runtime.torch, 'npu', SimpleNamespace(
        is_available=lambda: npu, synchronize=lambda: calls.append('npu_sync'),
        empty_cache=lambda: calls.append('npu_empty')), raising=False)
    monkeypatch.setattr(runtime.torch.cuda, 'is_available', lambda: cuda)
    monkeypatch.setattr(runtime.torch.cuda, 'synchronize', lambda: calls.append('cuda_sync'))
    monkeypatch.setattr(runtime.torch.cuda, 'empty_cache', lambda: calls.append('cuda_empty'))
    device = expected if expected == 'cpu' else f'{expected}:{0 if index is None else index}'
    assert runtime.default_device(index) == device
    runtime.synchronize()
    runtime.empty_cache()
    assert calls == ([] if expected == 'cpu' else [expected+'_sync', expected+'_empty'])


def test_repeated_logging_closes_old_file_and_writes_once(tmp_path):
    first = tmp_path/'first.log'
    second = tmp_path/'second.log'
    logger = runtime.setup_logging('runtime_test', first, 'DEBUG')
    old_file = next(h for h in logger.handlers if isinstance(h, logging.FileHandler))
    try:
        logger.debug('first-message')
        assert runtime.setup_logging('runtime_test', second) is logger
        assert old_file.stream is None
        assert len(logger.handlers) == 2
        logger.info('second-message')
        logger.debug('hidden-message')
        assert first.read_text().count('first-message') == 1
        assert 'second-message' not in first.read_text()
        assert second.read_text().count('second-message') == 1
        assert 'hidden-message' not in second.read_text()
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
