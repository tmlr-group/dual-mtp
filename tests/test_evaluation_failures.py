"""Incomplete evaluations cannot be mistaken for complete benchmark results."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from dualmtp import eval_glue, eval_math


class Model:
    mode = 'MTP'
    attention_backend = 'sdpa'

    def __init__(self, **kwargs):
        pass

    def generate(self, question, **kwargs):
        if question == 'failure':
            raise RuntimeError('simulated generation failure')
        return dict(text='yes', time=1., tokens=1, token_ids=[1], prompt=question,
                    prompt_token_ids=[0], rng_state_sha256={'torch_cpu': '0'*64}, acceptance_rate=.9)


@pytest.mark.parametrize('task', ['math', 'rte'])
@pytest.mark.parametrize('fails', [False, True])
def test_failure_records_and_complete_results(tmp_path, monkeypatch, task, fails):
    config = tmp_path/'config.yaml'
    config.write_text('model_name_or_path: offline\n')
    data = tmp_path/'data.jsonl'
    data.write_text('{}\n')
    args = SimpleNamespace(output_dir=str(tmp_path/'out'), cfg=str(config),
        model_path=None, head_path='unused', lora_path=None, data=str(data),
        seed=42, temperature=.7, max_gen_len=2, npu_id=0,
        log_level='INFO', attention_backend='sdpa',
        residual_lmhead=False, num_questions=-1, task=task, max_samples=0)
    questions = ['success', 'failure' if fails else 'success']
    if task == 'math':
        module = eval_math
        monkeypatch.setattr(module, 'MathGenerationModel', Model)
        monkeypatch.setattr(module, 'score_answer', lambda text, gt: dict(
            correct=True, answer='yes', answer_source='test', status='correct'))
        monkeypatch.setattr(module, 'load_dataset', lambda path: (
            [dict(question=text, index=i) for i, text in enumerate(questions)], {0:'yes', 1:'yes'}))
    else:
        module = eval_glue
        monkeypatch.setattr(module, 'GLUEGenerationModel', Model)
        monkeypatch.setattr(module, 'load_glue_eval_data', lambda *args: [
            dict(prompt=text, label=0, label_text='yes') for text in questions])
    if fails:
        with pytest.raises(RuntimeError, match='failed'):
            module.run_evaluation(args)
    else:
        module.run_evaluation(args)
    paths = list((tmp_path/'out').glob('eval_results_*.json'))
    journal = [json.loads(line) for line in (tmp_path/'out/per_question.jsonl').read_text().splitlines()]
    assert len(journal) == 2
    assert journal[0]['token_ids'] == [1]
    assert journal[0]['prompt'] == 'success'
    if fails:
        assert not paths
        return
    payload = json.loads(paths[0].read_text())
    summary = payload['summary']
    assert journal == payload['results']
    assert summary['status'] == ('incomplete' if fails else 'complete')
    assert summary['failed_samples'] == int(fails)
    if task == 'math':
        assert summary['results']['accuracy'] == 100.
        assert summary['results']['evaluated'] == 2 - int(fails)
        assert summary['metadata']['data_sha256'] == hashlib.sha256(data.read_bytes()).hexdigest()
        assert summary['metadata']['data_sha256_kind'] == 'file_bytes'
    else:
        assert summary['metrics']['accuracy'] == 1.
        assert summary['valid_predictions'] == 2 - int(fails)
        assert summary['metadata']['budget_unit'] == 'generated_tokens'
        assert summary['metadata']['prompt_included'] is False


@pytest.mark.parametrize('format', ['jsonl', 'parquet'])
def test_directory_evaluation_writes_final_results(tmp_path, monkeypatch, format):
    import pandas as pd
    config = tmp_path/'config.yaml'
    config.write_text('model_name_or_path: offline\n')
    data = tmp_path/'dataset'
    data.mkdir()
    rows = [{'question': 'success', 'answer': 'yes'}]
    if format == 'jsonl':
        (data/'test.jsonl').write_text(json.dumps(rows[0])+'\n')
    else:
        pd.DataFrame(rows).to_parquet(data/'test.parquet', index=False)
    args = SimpleNamespace(output_dir=str(tmp_path/'out'), cfg=str(config),
        model_path=None, head_path='unused', lora_path=None, data=str(data),
        seed=42, temperature=.7, max_gen_len=2, npu_id=0,
        log_level='INFO', attention_backend='sdpa', residual_lmhead=False, num_questions=-1)
    monkeypatch.setattr(eval_math, 'MathGenerationModel', Model)
    monkeypatch.setattr(eval_math, 'score_answer', lambda text, gt: dict(
        correct=True, answer='yes', answer_source='test', status='correct'))

    eval_math.run_evaluation(args)

    final, = (tmp_path/'out').glob('eval_results_*.json')
    payload = json.loads(final.read_text())
    journal = [json.loads(line) for line in (tmp_path/'out/per_question.jsonl').read_text().splitlines()]
    assert payload['results'] == journal
    assert payload['summary']['results'] == dict(total_questions=1, evaluated=1, correct=1, accuracy=100)
    records = [{'question': 'success', 'index': 0, 'ground_truth': 'yes'}]
    expected_hash = hashlib.sha256(json.dumps(records, ensure_ascii=False, sort_keys=True,
        separators=(',', ':')).encode('utf-8')).hexdigest()
    assert payload['summary']['metadata']['data_sha256'] == expected_hash
    assert payload['summary']['metadata']['data_sha256_kind'] == 'evaluation_records'

