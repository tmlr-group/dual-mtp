"""Train or evaluate Dual-MTP; print the command and settings before execution."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

REPRO = Path(__file__).resolve().parents[1]/'reproduction'
ROOT = REPRO.parent
PROTOCOLS = yaml.safe_load((REPRO/'configs/protocols.yaml').read_text(encoding='utf-8'))
_config_spec = importlib.util.spec_from_file_location('paper_configuration', ROOT/'scripts/configuration.py')
_configuration = importlib.util.module_from_spec(_config_spec)
_config_spec.loader.exec_module(_configuration)
load_config = _configuration.load_config
_settings_spec = importlib.util.spec_from_file_location('dualmtp_settings', ROOT/'src/dualmtp/settings.py')
_settings = importlib.util.module_from_spec(_settings_spec)
_settings_spec.loader.exec_module(_settings)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('train', 'evaluate'))
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--experiment', help='Selected experiment within a final paper catalog')
    p.add_argument('--method', choices=('ntp', 'mtp', 'dual'), help='Training objective; inferred from configuration')
    p.add_argument('--checkpoint', type=Path, help='Training output directory with adapter or backbone weights and optional draft heads')
    p.add_argument('--model-path', help='Local model path or cached public model ID')
    p.add_argument('--data', type=Path)
    p.add_argument('--task', choices=('math', 'gsm8k', 'cola', 'mrpc', 'rte', 'wnli'), default='math')
    p.add_argument('--seed', type=int, default=42, help='Evaluation seed; training seeds are read from YAML/runtime')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--device-type', choices=('cuda', 'npu'), default='cuda', help='Training or evaluation device type')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--execute', action='store_true', help='Execute the displayed plan')
    p.add_argument('--resume', action='store_true', help='Resume training from the latest checkpoint in the output directory')
    return p


def build_checkpoint_args(checkpoint, cfg):
    """Resolve saved adapter and full-backbone layouts, including Trainer saves."""
    for adapter in (checkpoint/'lora_adapter', checkpoint):
        if (adapter/'adapter_config.json').is_file():
            return ['--lora-path', str(adapter)]
    for backbone in (checkpoint/'backbone', checkpoint, checkpoint/'lora_adapter'):
        if (backbone/'config.json').is_file():
            return ['--model-path', str(backbone)]
    # Planning also supports checkpoints that have not been trained yet.
    if cfg.get('pretrained_lora_path') or cfg.get('lora_config', {}).get('enabled', False):
        return ['--lora-path', str(checkpoint/'lora_adapter')]
    return ['--model-path', str(checkpoint/'backbone')]


def build_plan(args):
    config_path = args.config.resolve()
    cfg = load_config(config_path, args.experiment)
    output = args.output_dir.resolve()
    if args.resume and args.action != 'train':
        raise ValueError('--resume applies to training only')
    method = _settings.infer_method(cfg)
    if args.method and args.method != method:
        raise ValueError(f'--method {args.method} conflicts with the configured {method} objective')
    cfg['causal_prefix_reuse'] = _settings.normalize_cpr_settings(cfg)
    effective_path = output/'reproduction_config.yaml'
    if args.model_path:
        cfg['model_name_or_path'] = args.model_path
    for key in ('data_path', 'head_initialization_cache_path', 'pretrained_lora_path'):
        if cfg.get(key) and not Path(cfg[key]).is_absolute():
            cfg[key] = str((ROOT/cfg[key]).resolve())
    if args.data and args.action == 'train':
        cfg['data_path'] = str(args.data.resolve())
    cfg.setdefault('training_args', {})['output_dir'] = str(output)
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    python = sys.executable
    commands = []
    if args.action == 'train':
        command = [python, '-m', 'dualmtp.train_mtp']
        command += ['--config', str(effective_path), '--output_dir', str(output)]
        if args.device_type == 'npu':
            command += ['--npu_id', '0']
        commands.append(command)
    else:
        if not checkpoint or not args.data:
            raise ValueError('Evaluation requires --checkpoint and --data')
        math_task = args.task in ('math', 'gsm8k')
        cap = PROTOCOLS['math_max_gen_len' if math_task else 'glue_max_gen_len']
        module = 'dualmtp.eval_math' if math_task else 'dualmtp.eval_glue'
        command = [python, '-m', module, '--cfg', str(effective_path),
                   '--data', str(args.data.resolve()),
                   '--max-gen-len', str(cap),
                   '--temperature', str(PROTOCOLS['temperature']), '--seed', str(args.seed), '--output-dir', str(output)]
        command += build_checkpoint_args(checkpoint, cfg)
        if not math_task:
            command += ['--task', args.task]
        if args.device_type == 'npu':
            command += ['--npu_id' if math_task else '--npu-id', '0']
        if method != 'ntp':
            command += ['--head-path', str(checkpoint/'dualmtp_lm_head.safetensors')]
        commands.append(command)
    env = {'PYTHONPATH': str(ROOT/'src'),
           'CUDA_VISIBLE_DEVICES': str(args.gpu),
           'TOKENIZERS_PARALLELISM': 'false'}
    if args.device_type == 'npu':
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['ASCEND_RT_VISIBLE_DEVICES'] = str(args.gpu)
    return {'action': args.action, 'cwd': str(ROOT), 'env': env,
            'effective_config_path': str(effective_path), 'effective_config': cfg,
            'commands': commands}


def prepare_output(plan, *, resume=False):
    output = Path(plan['effective_config_path']).parent
    plan_path = output/'reproduction_plan.json'
    if resume:
        previous = json.loads(plan_path.read_text(encoding='utf-8'))
        previous['effective_config']['causal_prefix_reuse'] = _settings.normalize_cpr_settings(
            previous['effective_config'])
        previous_training = {k: v for k, v in previous['effective_config'].items() if k != 'evaluation'}
        current_training = {k: v for k, v in plan['effective_config'].items() if k != 'evaluation'}
        if (previous_training != current_training
                or previous['commands'][0][1:] != plan['commands'][0][1:]):
            raise ValueError('Resume with the same training settings and command')
        checkpoints = [p for p in output.glob('checkpoint-*')
                       if p.name.removeprefix('checkpoint-').isdigit()
                       and (p/'trainer_state.json').is_file()]
        if not checkpoints:
            raise ValueError('No training checkpoint found in the output directory')
        return
    if plan_path.exists():
        raise ValueError('Output already contains a reproduction plan; use --resume or choose a fresh directory')
    output.mkdir(parents=True, exist_ok=True)
    Path(plan['effective_config_path']).write_text(yaml.safe_dump(plan['effective_config'], sort_keys=False), encoding='utf-8')
    plan_path.write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')


def main():
    p = build_parser()
    args = p.parse_args()
    try:
        plan = build_plan(args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(plan, indent=2))
    for command in plan['commands']:
        print(shlex.join(command))
    if not args.execute:
        return
    if os.name == 'nt':
        p.error('Training and evaluation run on Linux; command planning also works on Windows')
    try:
        prepare_output(plan, resume=args.resume)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    env = os.environ.copy()
    env.update(plan['env'])
    for command in plan['commands']:
        subprocess.run(command, cwd=plan['cwd'], env=env, check=True)


if __name__ == '__main__':
    main()
