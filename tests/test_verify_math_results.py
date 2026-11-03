"""Reject corrupt journals, excess tokens and inconsistent final-answer scores."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('verify_math_results', ROOT/'scripts/verify_math_results.py')
MODULE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MODULE)


def fixture_payload():
    return {'summary': {'status': 'complete', 'failed_samples': 0,
                'metadata': {'scoring_protocol': 'final-answer', 'max_gen_len': 2048,
                             'budget_unit': 'generated_tokens'},
                'results': {'total_questions': 1, 'evaluated': 1, 'correct': 1, 'accuracy': 100}},
            'results': [{'index': 0, 'full_response': '42', 'ground_truth': '42',
                         'model_answer': '42', 'correct': True, 'tokens': 1, 'token_ids': [1]}]}


@pytest.mark.parametrize('corruption', [None, 'journal', 'tokens', 'duplicate', 'score', 'summary',
                                      'correct_count', 'missing_correct_count'])
def test_verification_checks_every_record(tmp_path, corruption):
    payload = fixture_payload()
    row = payload['results'][0]
    if corruption == 'tokens':
        row['token_ids'] = [1] * 2049
        row['tokens'] = 2049
    elif corruption == 'duplicate':
        payload['results'].append(copy.deepcopy(row))
    elif corruption == 'score':
        row['correct'] = False
    elif corruption == 'summary':
        payload['summary']['results']['accuracy'] = 0
    elif corruption == 'correct_count':
        payload['summary']['results']['correct'] = 0
    elif corruption == 'missing_correct_count':
        del payload['summary']['results']['correct']
    result, journal = tmp_path/'results.json', tmp_path/'per_question.jsonl'
    result.write_text(json.dumps(payload))
    journal.write_text('\n'.join(json.dumps(row) for row in payload['results'])+'\n')
    if corruption == 'journal':
        journal.write_text('{}\n')
    if corruption:
        with pytest.raises(ValueError):
            MODULE.verify_results(result, journal, 1)
    else:
        report = MODULE.verify_results(result, journal, 1)
        assert report['accuracy'] == 100 and report['status'] == 'pass'
