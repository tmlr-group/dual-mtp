"""Configuration routing and paper evaluation protocols."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import copy
import json
import yaml

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT/'reproduction'
spec = importlib.util.spec_from_file_location('paper_run', ROOT/'scripts/run_experiment.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def plan(tmp_path, action='train', catalog='main_qwen2_5_1_5b', experiment='dual_math500', *extra):
    args = runner.build_parser().parse_args([action, '--config', str(REPRO/f'configs/final/{catalog}.yaml'),
        '--experiment', experiment, '--output-dir', str(tmp_path/'out'), *extra])
    return runner.build_plan(args)


def arg(command, flag):
    return command[command.index(flag)+1]


@pytest.mark.parametrize(('method', 'experiment', 'module'), [
    ('dual', 'dual_math500', 'train_mtp'), ('mtp', 'mtp_math500', 'train_mtp'),
    ('ntp', 'ntp_math500', 'train_mtp'),
])
def test_paper_training_routes_to_main(tmp_path, method, experiment, module):
    result = plan(tmp_path, 'train', 'main_qwen2_5_1_5b', experiment, '--method', method)
    assert result['commands'][0][1:3] == ['-m', 'dualmtp.'+module]
    assert result['effective_config']['causal_prefix_reuse']['enabled'] is (method == 'dual')
    assert result['effective_config']['training_args']['gradient_checkpointing'] is (method != 'dual')
    inferred = plan(tmp_path, 'train', 'main_qwen2_5_1_5b', experiment)
    assert inferred['commands'] == result['commands']


def test_method_override_cannot_silently_change_the_objective(tmp_path):
    with pytest.raises(ValueError, match='conflicts with'):
        plan(tmp_path, 'train', 'main_qwen2_5_1_5b', 'mtp_math500', '--method', 'dual')
    with pytest.raises(ValueError, match='conflicts with'):
        plan(tmp_path, 'train', 'main_qwen2_5_1_5b', 'dual_math500', '--method', 'mtp')


@pytest.mark.parametrize('backend', ['cache', 'flex'])
def test_dual_example_routes_both_cpr_backends_to_single_trainer(tmp_path, backend):
    source = yaml.safe_load((ROOT/'configs/examples/qwen1_5b_math_dual.yaml').read_text())
    config = copy.deepcopy(source)
    config['causal_prefix_reuse']['backend'] = backend
    if backend == 'flex':
        config['training_args']['per_device_train_batch_size'] = 1
        config['training_args']['gradient_accumulation_steps'] = 16
    path = tmp_path/'dual.yaml'
    path.write_text(yaml.safe_dump(config))
    args = runner.build_parser().parse_args(['train', '--config', str(path),
                                       '--output-dir', str(tmp_path/'out')])
    result = runner.build_plan(args)
    assert result['commands'][0][2] == 'dualmtp.train_mtp'
    cfg = result['effective_config']
    assert cfg['causal_prefix_reuse']['enabled'] is True
    assert cfg['causal_prefix_reuse']['backend'] == backend
    training = cfg['training_args']
    assert training['per_device_train_batch_size'] * training['gradient_accumulation_steps'] == 16
    assert cfg['loss_weights'] == source['loss_weights']
    assert cfg['simulated_annealing'] == source['simulated_annealing']
    args.device_type = 'npu'
    result = runner.build_plan(args)
    assert '--npu_id' in result['commands'][0]


@pytest.mark.parametrize(('task', 'module', 'cap'), [('math', 'eval_math', '2048'), ('cola', 'eval_glue', '16')])
def test_main_evaluation_caps_and_seed(tmp_path, task, module, cap):
    result = plan(tmp_path, 'evaluate', 'main_qwen2_5_1_5b', 'dual_math500',
                  '--checkpoint', 'weights', '--data', 'data.jsonl', '--task', task, '--seed', '123')
    cmd = result['commands'][0]
    assert cmd[2] == 'dualmtp.'+module
    assert arg(cmd, '--max-gen-len') == cap
    assert arg(cmd, '--temperature') == '0.7'
    assert arg(cmd, '--seed') == '123'
    assert '--head-path' in cmd and '--lora-path' in cmd


def test_main_verification_threshold_is_fixed(tmp_path):
    with pytest.raises(SystemExit):
        plan(tmp_path, 'evaluate', 'main_qwen2_5_1_5b', 'dual_math500',
             '--checkpoint', 'weights', '--data', 'data.jsonl', '--kv', '2')


@pytest.mark.parametrize('method', ['dual', 'ntp'])
def test_evaluation_without_lora_loads_saved_backbone(tmp_path, method):
    config = dict(model_name_or_path='original-model', lora_config={'enabled': False},
                  head_num=0 if method == 'ntp' else 3, training_args={})
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(config))
    checkpoint = tmp_path/'checkpoint'
    args = runner.build_parser().parse_args(['evaluate', '--config', str(path), '--method', method,
        '--checkpoint', str(checkpoint), '--data', 'data.jsonl', '--output-dir', str(tmp_path/'eval')])
    command = runner.build_plan(args)['commands'][0]
    assert '--lora-path' not in command
    assert arg(command, '--model-path') == str(checkpoint/'backbone')
    assert ('--head-path' in command) == (method != 'ntp')


@pytest.mark.parametrize(('relative', 'metadata', 'flag'), [
    ('lora_adapter', 'adapter_config.json', '--lora-path'),
    ('.', 'adapter_config.json', '--lora-path'),
    ('backbone', 'config.json', '--model-path'),
    ('.', 'config.json', '--model-path'),
    ('lora_adapter', 'config.json', '--model-path'),
])
def test_saved_checkpoint_layout_controls_evaluation(tmp_path, relative, metadata, flag):
    checkpoint = tmp_path/'checkpoint'
    weights = checkpoint/relative
    weights.mkdir(parents=True)
    (weights/metadata).write_text('{}')
    config = {'lora_config': {'enabled': False}, 'pretrained_lora_path': 'source_adapter'}
    assert runner.build_checkpoint_args(checkpoint, config) == [flag, str(weights)]


def test_stage_two_adapter_is_planned_before_checkpoint_exists(tmp_path):
    checkpoint = tmp_path/'checkpoint'
    config = {'pretrained_lora_path': 'source_adapter', 'lora_config': {'enabled': False}}
    assert runner.build_checkpoint_args(checkpoint, config) == ['--lora-path', str(checkpoint/'lora_adapter')]


@pytest.mark.parametrize('script', ['train.py', 'evaluate.py'])
def test_outer_scripts_print_plan_without_creating_output(tmp_path, script):
    output = tmp_path/'not_created'
    args = [] if script == 'train.py' else ['--checkpoint', 'weights', '--data', 'data.jsonl']
    result = subprocess.run([sys.executable, str(ROOT/'scripts'/script), '--config',
        str(REPRO/'configs/final/main_qwen2_5_1_5b.yaml'), '--experiment', 'dual_math500',
        '--output-dir', str(output), *args], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'dualmtp.' in result.stdout
    assert not output.exists()


def test_reproduction_contains_only_configs_and_results():
    assert {p.name for p in REPRO.iterdir() if p.is_dir()} == {'configs', 'results'}
    assert not list(REPRO.rglob('*.py'))


@pytest.mark.parametrize(('method', 'device', 'heads', 'mask', 'enabled'), [
    ('dual', 'cuda', 3, .1, True), ('mtp', 'npu', 3, 0., False),
    ('ntp', 'npu', 0, 0., False),
])
def test_standalone_defaults_match_the_trainer(tmp_path, method, device, heads, mask, enabled):
    path = tmp_path/'standalone.yaml'
    config = dict(model_name_or_path='offline', head_num=heads,
                  loss_weights=dict(mask=mask), training_args=dict(learning_rate=.001))
    path.write_text(yaml.safe_dump(config))
    args = runner.build_parser().parse_args(['train', '--config', str(path), '--method', method,
        '--device-type', device, '--output-dir', str(tmp_path/'out')])
    result = runner.build_plan(args)
    assert result['effective_config']['causal_prefix_reuse']['enabled'] is enabled


def test_resume_keeps_the_original_configuration_and_plan(tmp_path):
    result = plan(tmp_path)
    runner.prepare_output(result)
    output = Path(result['effective_config_path']).parent
    old_plan = json.loads((output/'reproduction_plan.json').read_text())
    old_plan['effective_config']['causal_prefix_reuse'] = {'enabled': True, 'backend': 'cache'}
    (output/'reproduction_plan.json').write_text(json.dumps(old_plan))
    checkpoint = output/'checkpoint-1'
    checkpoint.mkdir()
    (checkpoint/'trainer_state.json').write_text(json.dumps({'global_step': 1}))
    before = (output/'reproduction_plan.json').read_bytes()
    runner.prepare_output(result, resume=True)
    assert (output/'reproduction_plan.json').read_bytes() == before
    with pytest.raises(ValueError, match='--resume'):
        runner.prepare_output(result)
    changed = copy.deepcopy(result)
    changed['effective_config']['training_args']['learning_rate'] *= 2
    with pytest.raises(ValueError, match='same training settings'):
        runner.prepare_output(changed, resume=True)
    changed = copy.deepcopy(result)
    changed['effective_config']['causal_prefix_reuse']['enabled'] = False
    with pytest.raises(ValueError, match='same training settings'):
        runner.prepare_output(changed, resume=True)


def test_resume_requires_a_checkpoint(tmp_path):
    result = plan(tmp_path)
    runner.prepare_output(result)
    with pytest.raises(ValueError, match='No training checkpoint'):
        runner.prepare_output(result, resume=True)


@pytest.mark.parametrize(('catalog', 'experiment'), [
    ('main_llama3_2_1b', 'mtp_gsm8k'), ('main_qwen2_5_1_5b', 'ntp_math500')])
def test_training_repeats_share_settings_and_use_separate_outputs(tmp_path, catalog, experiment):
    plans = [plan(tmp_path/f'run{repeat}', 'train', catalog, experiment)
             for repeat in (1, 2, 3)]
    outputs = [p['effective_config']['training_args'].pop('output_dir') for p in plans]
    assert len(set(outputs)) == 3
    assert plans[0]['effective_config'] == plans[1]['effective_config'] == plans[2]['effective_config']
    for result, output in zip(plans, outputs):
        assert arg(result['commands'][0], '--output_dir') == output
        assert Path(arg(result['commands'][0], '--config')).parent == Path(output)


@pytest.mark.parametrize('task', ['math', 'cola'])
def test_npu_evaluation_uses_visible_device_zero(tmp_path, task):
    result = plan(tmp_path, 'evaluate', 'main_qwen2_5_1_5b', 'dual_math500',
                  '--checkpoint', 'weights', '--data', 'data.jsonl', '--task', task,
                  '--device-type', 'npu', '--gpu', '3')
    command = result['commands'][0]
    assert arg(command, '--npu_id' if task == 'math' else '--npu-id') == '0'
    assert result['env']['ASCEND_RT_VISIBLE_DEVICES'] == '3'


def test_exported_config_keeps_math_token_budget_after_renaming(tmp_path):
    cfg = runner.load_config(REPRO/'configs/final/main_qwen2_5_1_5b.yaml',
                                    experiment='dual_math500')
    path = tmp_path/'experiment.yaml'
    path.write_text(yaml.safe_dump(cfg))
    args = runner.build_parser().parse_args(['evaluate', '--config', str(path), '--checkpoint', 'weights',
        '--data', 'data.jsonl', '--output-dir', str(tmp_path/'eval')])
    assert arg(runner.build_plan(args)['commands'][0], '--max-gen-len') == '2048'
