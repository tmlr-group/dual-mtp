import importlib.util
import json
from pathlib import Path
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_run_aggregation(tmp_path):
    mod = load_script("aggregate_runs")
    paths = []
    for index, value in enumerate([41.0, 43.0, 45.0]):
        path = tmp_path / f"seed{index}.json"
        path.write_text(json.dumps({"metrics": {"accuracy": value}}))
        paths.append(path)
    result = mod.aggregate(paths, "metrics.accuracy", 1)
    assert result["mean"] == 43.0
    assert result["std"] == 2.0
    assert len(result["selected_runs"]) == 3
    with pytest.raises(ValueError, match="duplicate"):
        mod.aggregate(paths + paths[:1], "metrics.accuracy")
    with pytest.raises(ValueError, match="more selected"):
        mod.aggregate(paths[:1], "metrics.accuracy")


@pytest.mark.parametrize('summary', [
    {'status': 'incomplete', 'failed_samples': 1},
    {'status': 'complete', 'failed_samples': 1},
    {'results': {'total_questions': 500, 'evaluated': 499}},
    {'total_samples': 71, 'valid_predictions': 70},
])
def test_aggregation_requires_explicit_partial_run_override(tmp_path, summary):
    mod = load_script('aggregate_runs')
    path = tmp_path/'partial.json'
    path.write_text(json.dumps({'summary': summary, 'accuracy': 90.0}))
    with pytest.raises(ValueError, match='Incomplete evaluation'):
        mod.aggregate([path], 'accuracy', ddof=0)
    result = mod.aggregate([path], 'accuracy', ddof=0, allow_incomplete=True)
    assert result['mean'] == 90.0
    assert result['allow_incomplete'] is True


def test_complete_evaluation_can_include_invalid_predictions(tmp_path):
    mod = load_script('aggregate_runs')
    path = tmp_path/'complete.json'
    path.write_text(json.dumps({'summary': {'status': 'complete', 'failed_samples': 0,
        'total_samples': 71, 'valid_predictions': 70, 'metrics': {'accuracy': 0.5}}}))
    assert mod.aggregate([path], 'summary.metrics.accuracy', ddof=0)['mean'] == 0.5


@pytest.mark.parametrize('corruption', ['evaluated_count', 'row_count', 'duplicate_index', 'row_error'])
def test_complete_status_cannot_bypass_record_checks(tmp_path, corruption):
    mod = load_script('aggregate_runs')
    payload = {'summary': {'status': 'complete', 'failed_samples': 0,
                          'results': {'total_questions': 2, 'evaluated': 2, 'accuracy': 100}},
               'results': [{'index': 0, 'correct': True}, {'index': 1, 'correct': True}]}
    if corruption == 'evaluated_count':
        payload['summary']['results']['evaluated'] = 1
    elif corruption == 'row_count':
        payload['results'].pop()
    elif corruption == 'duplicate_index':
        payload['results'][1]['index'] = 0
    else:
        payload['results'][1]['error'] = 'generation failed'
    path = tmp_path/'run.json'
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match='Incomplete evaluation'):
        mod.aggregate([path], 'summary.results.accuracy', ddof=0)
    assert mod.aggregate([path], 'summary.results.accuracy', ddof=0,
                         allow_incomplete=True)['allow_incomplete'] is True


def test_aggregation_accepts_complete_records(tmp_path):
    mod = load_script('aggregate_runs')
    path = tmp_path/'complete.json'
    path.write_text(json.dumps({'summary': {'status': 'complete', 'failed_samples': 0,
        'results': {'total_questions': 2, 'evaluated': 2, 'correct': 1, 'accuracy': 50}},
        'results': [{'index': 0, 'correct': True}, {'index': 1, 'correct': False}]}))
    assert mod.aggregate([path], 'summary.results.accuracy', ddof=0)['mean'] == 50


def test_glue_complete_status_requires_all_saved_rows(tmp_path):
    mod = load_script('aggregate_runs')
    path = tmp_path/'partial.json'
    path.write_text(json.dumps({'summary': {'status': 'complete', 'failed_samples': 0,
        'total_samples': 71, 'valid_predictions': 71, 'metrics': {'accuracy': 1}},
        'results': [{'prediction': 0, 'label': 0}]}))
    with pytest.raises(ValueError, match='Incomplete evaluation'):
        mod.aggregate([path], 'summary.metrics.accuracy', ddof=0)


def test_configurations_have_public_paths_and_valid_training_blocks():
    files = list((ROOT / "configs").rglob("*.yaml"))
    assert files
    for path in files:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(config["model_name_or_path"], str), path
        assert not config["model_name_or_path"].startswith("/"), path
        assert not Path(config["data_path"]).is_absolute(), path
        assert config["training_args"]["learning_rate"] > 0, path
        assert config["head_num"] >= 0, path


def test_glue_label_semantics():
    mod = load_script("prepare_glue_tasks")
    sample = {"sentence1": "P", "sentence2": "H", "label": 0}
    assert mod.format_label(sample, mod.TASK_INFO["rte"]) == "yes"
    assert mod.format_label(sample, mod.TASK_INFO["wnli"]) == "no"
    assert "Premise: P" in mod.format_prompt(sample, mod.TASK_INFO["rte"])


def test_aggregation_refuses_mixed_scoring_or_budget(tmp_path):
    mod = load_script('aggregate_runs')
    paths = []
    for index, budget in enumerate([2048, 4096]):
        path = tmp_path/f'run{index}.json'
        path.write_text(json.dumps({'accuracy': 50, 'summary': {'metadata': {
            'scoring_protocol': 'final-answer', 'max_gen_len': budget,
            'budget_unit': 'generated_tokens'}}}))
        paths.append(path)
    with pytest.raises(ValueError, match='inconsistent'):
        mod.aggregate(paths, 'accuracy')


def test_data_roundtrip(tmp_path):
    mod = load_script("prepare_math_data")
    rows = [{"problem": "1+1", "solution": "2"}]
    import pandas as pd
    info = mod.write_rows(tmp_path / "train.parquet", rows)
    assert info["rows"] == 1
    assert len(info["sha256"]) == 64
    assert pd.read_parquet(tmp_path / "train.parquet").to_dict("records") == rows


@pytest.mark.parametrize('corruption,exit_code', [(None, 0), ('content', 1), ('selection', 2)])
def test_prepared_data_manifest_verification(tmp_path, monkeypatch, corruption, exit_code):
    prepare = load_script('prepare_math_data')
    verifier = load_script('verify_data')
    files = ['math500_test.jsonl', 'math_train_7500.parquet', 'gsm8k/test.jsonl']
    outputs = []
    for name in files:
        entry = prepare.write_rows(tmp_path/name, [{'problem': '1+1', 'answer': '2'}])
        outputs.append({**entry, 'file': name})
    manifest = tmp_path/'all_manifest.json'
    manifest.write_text(json.dumps({'sources': [], 'outputs': outputs}))
    if corruption == 'content':
        (tmp_path/files[0]).write_text('{}\n')
    selected = files if corruption != 'selection' else ['missing.jsonl']
    argv = ['verify_data', '--data-root', str(tmp_path), '--manifest', str(manifest)]
    for name in selected:
        argv.extend(['--dataset', name])
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit) as exc:
        verifier.main()
    assert exc.value.code == exit_code
