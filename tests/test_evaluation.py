"""Evaluation configuration and attention backend selection."""
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from dualmtp import eval_glue, eval_math, generation


def test_math_evaluation_requires_an_explicit_config(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['eval_math', '--data', 'data.jsonl'])
    with pytest.raises(SystemExit) as error:
        eval_math.parse_args()
    assert error.value.code == 2
    assert '--cfg' in capsys.readouterr().err


@pytest.mark.parametrize(('requested', 'unavailable', 'expected'), [
    ('auto', (), ['sdpa']),
    ('auto', ('sdpa',), ['sdpa', 'flash_attention_2']),
    ('auto', ('sdpa', 'flash_attention_2'), ['sdpa', 'flash_attention_2', 'eager']),
    ('sdpa', (), ['sdpa']),
    ('flash_attention_2', (), ['flash_attention_2']),
    ('eager', (), ['eager']),
])
def test_attention_selection_records_the_loaded_backend(monkeypatch, requested, unavailable, expected):
    monkeypatch.setattr(sys, 'argv', ['eval_math', '--cfg', 'model.yaml',
                                    '--data', 'data.jsonl', '--attention-backend', requested])
    args = eval_math.parse_args()
    model = eval_math.MathGenerationModel.__new__(eval_math.MathGenerationModel)
    model.attention_backend = args.attention_backend
    model.device = 'cpu'
    model.dtype = torch.float32
    base = torch.nn.Linear(2, 2)
    attempts = []
    monkeypatch.setattr(generation.transformers.AutoConfig, 'from_pretrained',
                        lambda *a, **kw: SimpleNamespace())

    def load(path, **kwargs):
        assert path == 'offline'
        backend = kwargs['attn_implementation']
        attempts.append(backend)
        if backend in unavailable:
            raise ImportError(backend)
        return base

    monkeypatch.setattr(generation.transformers.AutoModelForCausalLM, 'from_pretrained', load)
    model._load_model('offline')
    assert attempts == expected
    assert model.attention_backend == expected[-1]
    assert model.base_model is base
    assert not base.training


@pytest.mark.parametrize('suffix', ['.json', '.jsonl'])
def test_math_questions_answers_and_source_indices(tmp_path, suffix):
    rows = [{'question': 'Q1', 'problem': 'ignored', 'answer': 'steps #### 42'},
            {'problem': 'Q2', 'answer': ' 1/2 '}, {'question': 'Q3'}]
    path = tmp_path/f'data{suffix}'
    if suffix == '.jsonl':
        path.write_text(json.dumps(rows[0])+'\n\ninvalid\n'+
                        '\n'.join(map(json.dumps, rows[1:])), encoding='utf-8')
        indices = [0, 3, 4]
    else:
        path.write_text(json.dumps(rows), encoding='utf-8')
        indices = [0, 1, 2]
    questions, answers = eval_math.load_dataset(str(path))
    assert questions == [{'question': f'Q{i+1}', 'index': index}
                         for i, index in enumerate(indices)]
    assert answers == {indices[0]: '42', indices[1]: '1/2'}


def test_math_parquet_retains_row_indices(tmp_path):
    path = tmp_path/'data.parquet'
    pd.DataFrame({'problem': ['Q1', 'Q2'], 'answer': ['#### 2', '3']},
                 index=[8, 2]).to_parquet(path)
    assert eval_math.load_dataset(str(path)) == (
        [{'question': 'Q1', 'index': 8}, {'question': 'Q2', 'index': 2}], {8: '2', 2: '3'})


@pytest.mark.parametrize('huggingface_available', [True, False])
def test_local_math_directory_uses_test_split(tmp_path, monkeypatch, huggingface_available):
    main = tmp_path/'main'
    main.mkdir()
    first = {'question': 'Q1', 'answer': '#### 2'}
    second = {'question': 'Q2', 'answer': '3'}
    pd.DataFrame([second]).to_parquet(main/'test-00001.parquet')
    pd.DataFrame([first]).to_parquet(main/'test-00000.parquet')
    (tmp_path/'train.jsonl').write_text(json.dumps({'question': 'Training question'}))

    def load(path, *, split):
        assert path == str(tmp_path) and split == 'test'
        if not huggingface_available:
            raise ValueError('No HuggingFace test split')
        return [first, second]

    monkeypatch.setattr(eval_math, 'hf_load_dataset', load)
    questions, answers = eval_math.load_dataset(str(tmp_path))
    assert questions == [{'question': 'Q1', 'index': 0}, {'question': 'Q2', 'index': 1}]
    assert answers == {0: '2', 1: '3'}


def test_math_directory_prefers_test_jsonl(tmp_path):
    for name in ('test', 'train', 'data'):
        (tmp_path/f'{name}.jsonl').write_text(json.dumps({'question': name, 'answer': '1'}))
    pd.DataFrame([{'question': 'parquet'}]).to_parquet(tmp_path/'data.parquet')
    assert eval_math.load_dataset(str(tmp_path)) == ([{'question': 'test', 'index': 0}], {0: '1'})


@pytest.mark.parametrize(('text', 'labels'), [
    (' YES.', [1, 1, 0, 1]), ('No', [0, 0, 1, 0]),
    ('The sentence is unacceptable.', [0, 0, 1, 0]),
    ('Answer: not_equivalent', [0, 0, 1, 0]),
    ('Answer: equivalent', [0, 1, 1, 0]), ('', [0, 0, 1, 0]),
])
def test_glue_answer_labels(text, labels):
    assert [eval_glue.parse_classification_answer(text, task)
            for task in ('cola', 'mrpc', 'rte', 'wnli')] == labels


@pytest.mark.parametrize(('task', 'extra_metrics'), [
    ('cola', {'matthews_correlation': 1 / 3**.5}),
    ('mrpc', {'f1': .8, 'combined': .775}), ('rte', {}), ('wnli', {}),
])
def test_glue_classification_metrics(task, extra_metrics):
    metrics = eval_glue.compute_metrics(task, [0, 1, 1, 1], [0, 1, 1, 0])
    assert metrics == pytest.approx({'accuracy': .75, **extra_metrics})


def test_glue_prompt_preserves_the_tokenizer_chat_template():
    def apply_chat_template(messages, **kwargs):
        assert messages == [{'role': 'user', 'content': 'Premise: P\nAnswer:'}]
        assert kwargs == {'tokenize': False, 'add_generation_prompt': True}
        return '<assistant><think>\n'

    model = eval_glue.GLUEGenerationModel.__new__(eval_glue.GLUEGenerationModel)
    model.tokenizer = SimpleNamespace(apply_chat_template=apply_chat_template)
    assert model.prepare_prompt('Premise: P\nAnswer:') == '<assistant><think>\n'
