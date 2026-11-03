"""Load paper catalogs and standalone training configurations."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


def _merge(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(reference, experiment=None):
    """Load a standalone YAML or merge a catalog's defaults with one experiment."""
    requested = Path(reference).resolve()
    if not requested.is_file():
        raise FileNotFoundError(f'Configuration does not exist: {requested}. Use an existing YAML or a final paper catalog.')
    config = yaml.safe_load(requested.read_text(encoding='utf-8-sig'))
    if isinstance(config, dict) and isinstance(config.get('experiments'), dict):
        choices = config.get('experiments', {})
        if not experiment:
            raise ValueError('Select --experiment from: ' + ', '.join(choices))
        if experiment not in choices:
            raise ValueError(f'Unknown experiment: {experiment}')
        config = _merge(config.get('defaults', {}), choices[experiment])
    elif experiment:
        raise ValueError('--experiment requires a final paper catalog')
    if not isinstance(config, dict) or not isinstance(config.get('training_args'), dict):
        raise ValueError('Expected a training configuration with a training_args mapping')
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['list', 'show', 'export'])
    parser.add_argument('config', type=Path, help='Existing final paper catalog or standalone YAML')
    parser.add_argument('--experiment', help='Selected experiment within a final paper catalog')
    parser.add_argument('--output', type=Path, help='Destination for a complete standalone YAML')
    args = parser.parse_args()
    if args.action == 'export' and not args.output:
        parser.error('export requires --output')
    if args.action != 'export' and args.output:
        parser.error('--output is only supported with export')
    if args.action == 'list':
        catalog = yaml.safe_load(args.config.read_text(encoding='utf-8'))
        if not isinstance(catalog, dict) or not isinstance(catalog.get('experiments'), dict):
            parser.error('list requires a final paper catalog')
        print('\n'.join(catalog['experiments']))
        return
    try:
        config = load_config(args.config, args.experiment)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.action == 'show':
        print(yaml.safe_dump(config, sort_keys=False), end='')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(yaml.safe_dump(config, sort_keys=False))
        print(args.output)


if __name__ == '__main__':
    main()
