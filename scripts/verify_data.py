"""Verify dataset files against a preparation manifest or the paper's checksums."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def verify(root, assets):
    results = []
    for asset in assets:
        path = root/asset['file'].removeprefix('data/')
        if not path.is_file():
            results.append({'file': asset['file'], 'status': 'missing'})
            continue
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024*1024), b''):
                digest.update(chunk)
        actual = digest.hexdigest()
        results.append({'file': asset['file'], 'status': 'match' if actual == asset['sha256'] else 'mismatch',
                        'expected_sha256': asset['sha256'], 'actual_sha256': actual})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--manifest', type=Path,
                   default=Path(__file__).resolve().parents[1]/'reproduction/results/datasets.json')
    p.add_argument('--dataset', action='append', help='File path recorded in the manifest; repeat to select several')
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    assets = manifest.get('assets', manifest.get('outputs'))
    if not isinstance(assets, list) or not assets:
        p.error('Manifest must contain a nonempty assets or outputs list')
    if args.dataset:
        selected = set(args.dataset)
        unknown = selected-{x['file'] for x in assets}
        if unknown:
            p.error('Unknown dataset: '+', '.join(sorted(unknown)))
        assets = [x for x in assets if x['file'] in selected]
    results = verify(args.data_root, assets)
    print(json.dumps(results, indent=2))
    raise SystemExit(any(x['status'] != 'match' for x in results))


if __name__ == '__main__':
    main()
