"""CPR default resolution and configuration validation in the main trainer."""

import copy

import pytest
import yaml
from pathlib import Path

from dualmtp.settings import normalize_cpr_settings, uses_dual_objective

ROOT = Path(__file__).resolve().parents[1]


def dual():
    return {'head_num': 3, 'loss_weights': {'unmask': 0.005, 'mask': 0.001},
            'simulated_annealing': {'initial_rate': 0.03},
            'lora_config': {'enabled': True, 'dropout': 0.01}}


def test_default_dual_enables_cpr_with_cache_backend():
    config = dual()
    before = copy.deepcopy(config)
    cpr = normalize_cpr_settings(config)
    assert cpr['enabled'] is True
    assert cpr['backend'] == 'cache' and cpr['gradient_equivalence'] == 'expectation'
    assert cpr['prefix_bucket_size'] == 1
    assert config == before


@pytest.mark.parametrize('change', [
    {'head_num': 0},
    {'loss_weights': {'mask': 0}},
    {'simulated_annealing': {'initial_rate': 0}},
])
def test_ntp_and_full_only_baselines_remain_disabled(change):
    config = dual()
    config.update(change)
    assert normalize_cpr_settings(config)['enabled'] is False


def test_explicit_switch_wins_over_default():
    config = dual()
    config['causal_prefix_reuse'] = {'enabled': False}
    assert normalize_cpr_settings(config)['enabled'] is False
    config['causal_prefix_reuse'] = {'enabled': True, 'backend': 'flex'}
    cpr = normalize_cpr_settings(config)
    assert cpr['enabled'] is True and cpr['backend'] == 'flex'


def test_uses_dual_objective_matches_mode_precedence():
    assert uses_dual_objective(dual()) is True
    assert uses_dual_objective({'head_num': 0}) is False
    assert uses_dual_objective({'simulated_annealing': {'initial_rate': 0.0}}) is False
    assert uses_dual_objective({'loss_weights': {'mask': 0.0}}) is False


@pytest.mark.parametrize(('overlay', 'message'), [
    ({'prefix_bucket_size': 0}, 'prefix_bucket_size'),
    ({'prefix_bucket_size': True}, 'prefix_bucket_size'),
    ({'enabled': 'yes'}, 'enabled'),
    ({'backend': 'hybrid'}, 'backend'),
    ({'gradient_equivalence': 'exact'}, 'gradient_equivalence'),
    ({'flex_block_size': 0}, 'flex_block_size'),
    ({'flex_packed_length_bucket': 0}, 'flex_packed_length_bucket'),
])
def test_invalid_values_raise(overlay, message):
    config = dual()
    config['causal_prefix_reuse'] = overlay
    with pytest.raises(ValueError, match=message):
        normalize_cpr_settings(config)


def test_non_mapping_block_raises():
    config = dual()
    config['causal_prefix_reuse'] = 'on'
    with pytest.raises(ValueError, match='mapping'):
        normalize_cpr_settings(config)


@pytest.mark.parametrize('backend', ['cache', 'flex'])
def test_dual_example_supports_both_cpr_backends(backend):
    path = ROOT / 'configs/examples' / 'qwen1_5b_math_dual.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    config['causal_prefix_reuse']['backend'] = backend
    if backend == 'flex':
        config['training_args']['per_device_train_batch_size'] = 1
        config['training_args']['gradient_accumulation_steps'] = 16
    cpr = normalize_cpr_settings(config)
    assert cpr['enabled'] is True and cpr['backend'] == backend
    training = config['training_args']
    assert training['per_device_train_batch_size'] * training['gradient_accumulation_steps'] == 16
    assert config['training_args'].get('gradient_checkpointing', False) is False


def test_main_dual_example_uses_cpr_by_default():
    config = yaml.safe_load((ROOT/'configs/examples/qwen1_5b_math_dual.yaml').read_text())
    explicit = normalize_cpr_settings(config)
    del config['causal_prefix_reuse']
    assert normalize_cpr_settings(config) == explicit
    assert explicit['enabled'] is True and explicit['backend'] == 'cache'
