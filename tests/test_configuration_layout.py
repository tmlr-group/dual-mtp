"""Test catalog selection and standalone configuration export."""
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from dualmtp.settings import infer_method, normalize_cpr_settings

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT/'reproduction'
spec = importlib.util.spec_from_file_location('configuration', ROOT/'scripts/configuration.py')
configuration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(configuration)


def test_missing_configuration_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match='existing YAML or a final paper catalog'):
        configuration.load_config(tmp_path/'missing.yaml')


@pytest.mark.parametrize(('catalog', 'ntp_math_tasks'), [
    ('main_llama3_2_1b', ('math500', 'gsm8k')),
    ('main_qwen2_5_1_5b', ('math500', 'gsm8k')),
    ('main_deepseek_r1_distill_qwen_7b', ('gsm8k',)),
    ('main_qwen2_5_7b', ()),
    ('main_llama3_8b', ()),
])
def test_required_paper_recipes(catalog, ntp_math_tasks):
    path = REPRO/'configs/final'/f'{catalog}.yaml'
    glue_tasks = ('cola', 'mrpc', 'rte', 'wnli')
    for method in ('ntp', 'mtp', 'dual'):
        math_tasks = ntp_math_tasks if method == 'ntp' else ('math500', 'gsm8k')
        for task in (*math_tasks, *glue_tasks):
            experiment = f'{method}_{task}'
            config = configuration.load_config(path, experiment=experiment)
            assert infer_method(config) == method, (catalog, experiment)
            dual = method == 'dual'
            assert config['training_args']['gradient_checkpointing'] is (not dual)
            assert config['training_args']['gradient_accumulation_reduction'] == 'sum'
            assert normalize_cpr_settings(config)['enabled'] is dual
            if dual:
                assert config['causal_prefix_reuse'] == {'enabled': True, 'backend': 'cache'}


def test_final_catalog_export_is_standalone_and_refuses_overwrite(tmp_path):
    catalog = REPRO/'configs/final/main_qwen2_5_7b.yaml'
    config = configuration.load_config(catalog, experiment='dual_cola')
    assert config['training_args']['output_dir'] == 'outputs/reproduction/qwen7b_glue/dualmtp_cola'
    output = tmp_path/'expanded.yaml'
    command = [sys.executable, str(ROOT/'scripts/configuration.py'), 'export', str(catalog),
               '--experiment', 'dual_cola', '--output', str(output)]
    first = subprocess.run(command, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert yaml.safe_load(output.read_text(encoding='utf-8')) == config
    expanded = configuration.load_config(output)
    assert expanded == config
    second = subprocess.run(command, capture_output=True, text=True)
    assert second.returncode != 0
    assert yaml.safe_load(output.read_text(encoding='utf-8')) == config


@pytest.mark.parametrize('catalog', ['main_llama3_8b', 'main_qwen2_5_7b'])
def test_math_and_gsm8k_share_the_selected_mtp_training_config(catalog):
    path = REPRO/f'configs/final/{catalog}.yaml'
    math = configuration.load_config(path, experiment='mtp_math500')
    gsm8k = configuration.load_config(path, experiment='mtp_gsm8k')
    assert math == gsm8k
    math['training_args']['learning_rate'] = 0
    assert gsm8k['training_args']['learning_rate'] > 0


def test_catalog_requires_an_explicit_experiment():
    with pytest.raises(ValueError, match='Select --experiment'):
        configuration.load_config(REPRO/'configs/final/main_qwen2_5_7b.yaml')
    with pytest.raises(ValueError, match='Unknown experiment'):
        configuration.load_config(REPRO/'configs/final/main_qwen2_5_7b.yaml', experiment='not-selected')
