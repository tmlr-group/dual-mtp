"""Reference results use the current scorer and agree with per-seed records."""
import json
import hashlib
from pathlib import Path
import statistics

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'reproduction/results'


def test_references_use_the_current_scoring_method():
    from dualmtp.rewards.final_answer import SCORING_PROTOCOL
    for name in ('main_table.json', 'table5_accuracy.json', 'accuracy_cells.json'):
        assert json.loads((RESULTS/name).read_text())['scoring_protocol'] == SCORING_PROTOCOL


def test_reference_accuracy_cells_and_averages():
    main = json.loads((RESULTS/'main_table.json').read_text(encoding='utf-8'))
    assert len(main['rows']) == 20
    cells = json.loads((RESULTS/'accuracy_cells.json').read_text(encoding='utf-8'))['cells']
    assert len(cells) == 147
    by_key = {(cell['table'], cell['key']): cell for cell in cells}
    assert len(by_key) == len(cells)
    for row in main['rows']:
        assert row['average'] == pytest.approx(statistics.mean(t['mean'] for t in row['tasks'].values()))
        for task in ('math500','gsm8k'):
            key = f"{row['model']}/{row['method']}/{task}"
            assert row['tasks'][task]['mean'] == by_key[1, key]['accuracy']
            assert row['tasks'][task]['sd'] == by_key[1, key]['sd']


def test_table5_means_and_both_sd_definitions_match_all_60_records():
    groups = json.loads((RESULTS/'table5_accuracy.json').read_text())['groups']
    assert len(groups) == 20
    for group in groups:
        assert {run['seed'] for run in group['runs']} == {42,123,456}
        values = []
        for run in group['runs']:
            assert run['questions'] == 1319
            expected = run['correct'] / 1319 * 100
            assert run['accuracy'] == pytest.approx(expected)
            values.append(expected)
        assert group['accuracy']['mean'] == pytest.approx(statistics.mean(values))
        assert group['accuracy']['sample_sd'] == pytest.approx(statistics.stdev(values))
        assert group['accuracy']['population_sd'] == pytest.approx(statistics.pstdev(values))


def test_glue_reference_scores_match_seed_records_and_token_budgets():
    main = json.loads((RESULTS/'main_table.json').read_text())
    glue_path = RESULTS/'glue_scores.json'
    glue = json.loads(glue_path.read_text())
    assert glue['max_new_tokens'] == 16 and not glue['prompt_included']
    assert len(glue['cells']) == 80
    assert sum(len(c['runs']) for c in glue['cells']) == 238
    assert sum(r['questions'] for c in glue['cells'] for r in c['runs']) == 106489
    source = next(s for s in main['sources'] if s['file'] == glue_path.name)
    assert source['sha256'] == hashlib.sha256(glue_path.read_bytes()).hexdigest()
    rows = {(r['model'], r['method']): r for r in main['rows']}
    for cell in glue['cells']:
        target = rows[cell['model'], cell['method']]['tasks'][cell['task']]
        scores = [r['score'] for r in cell['runs']]
        assert main['max_new_tokens'][cell['task']] == 16
        assert target['mean'] == pytest.approx(statistics.mean(scores))
        assert target['sample_sd'] == pytest.approx(statistics.stdev(scores))
        assert target['population_sd'] == pytest.approx(statistics.pstdev(scores))
        assert target['sd'] == target[target['sd_convention']]
        assert target['evaluation_records'] == len(scores)
        assert target['metric'] == cell['metric']
        assert len({r['seed'] for r in cell['runs']}) == len(scores)
    assert main['max_new_tokens']['math500'] == main['max_new_tokens']['gsm8k'] == 2048


def test_performance_results_cover_all_models_methods_and_tasks():
    main = json.loads((RESULTS/'main_table.json').read_text())
    performance = json.loads((RESULTS/'performance.json').read_text())
    throughput = performance['throughput']['rows']
    acceptance = performance['acceptance']['rows']
    expected = {(r['model'], r['method']) for r in main['rows']}
    assert len(throughput) == 40
    assert {(r['model'], r['method'], r['task']) for r in throughput} == {
        (model, method, task) for model, method in expected for task in ('math500', 'gsm8k')}
    for row in throughput:
        assert row['mean'] > 0 and row['sd'] >= 0 and row['speedup'] > 0
        if row['method'] == 'Base':
            assert row['speedup'] == 1
    assert len(acceptance) == 15
    assert {(r['model'], r['method']) for r in acceptance} == {
        (model, method) for model, method in expected if method != 'Base'}
    for row in acceptance:
        assert set(row['tasks']) == set(main['max_new_tokens'])
        assert 0 <= row['average'] <= 100
        for score in row['tasks'].values():
            assert 0 <= score['mean'] <= 100 and score['sd'] >= 0
