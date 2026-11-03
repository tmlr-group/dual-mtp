"""Aggregate an explicitly selected run list; preserve file identities and ddof."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def is_incomplete(payload):
    summary = payload.get('summary', {})
    if summary.get('status', 'complete') != 'complete' or summary.get('failed_samples', 0):
        return True
    results = summary.get('results', {})
    if 'total_questions' in results and 'evaluated' in results:
        if results['evaluated'] != results['total_questions']:
            return True
    expected = results.get('total_questions', summary.get('total_samples'))
    if expected is not None and 'results' in payload:
        rows = payload['results']
        if not isinstance(rows, list) or len(rows) != expected or any('error' in r for r in rows):
            return True
        if 'total_questions' in results:
            indices = [row.get('index') for row in rows]
            if None in indices or len(set(indices)) != expected:
                return True
    # Explicitly completed GLUE runs can include invalid (scored-wrong) predictions.
    if 'status' not in summary and 'total_samples' in summary and 'valid_predictions' in summary:
        return summary['valid_predictions'] != summary['total_samples']
    return False


def aggregate(files, metric, ddof=1, *, allow_incomplete=False):
    paths = [Path(p).resolve() for p in files]
    if len(set(paths)) != len(paths):
        raise ValueError("The selected run list contains duplicate files")
    if ddof not in (0, 1) or len(paths) <= ddof:
        raise ValueError("Need more selected runs than ddof (0 or 1)")
    values, selected, protocols = [], [], set()
    for path in paths:
        payload = path.read_bytes()
        value = json.loads(payload)
        metadata = value.get('summary', {}).get('metadata', {})
        protocols.add((metadata.get('scoring_protocol'),
                       metadata.get('max_gen_len'), metadata.get('budget_unit')))
        if is_incomplete(value) and not allow_incomplete:
            raise ValueError(f'Incomplete evaluation: {path.name}; select complete runs or use --allow-incomplete')
        for key in metric.split("."):
            value = value[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Metric {metric} must be a finite number in {path.name}")
        values.append(float(value))
        selected.append({"file": path.name, "sha256": hashlib.sha256(payload).hexdigest(), "value": value})
    if len(protocols) != 1:
        raise ValueError('Selected runs have inconsistent scoring protocols or token budgets')
    mean = math.fsum(values) / len(values)
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - ddof))
    return {"metric": metric, "n": len(values), "ddof": ddof, "mean": mean, "std": sd,
            "allow_incomplete": allow_incomplete,
            "scoring_and_budget": list(next(iter(protocols))),
            "selected_runs": selected}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--files", type=Path, nargs="+", required=True)
    p.add_argument("--metric", required=True, help="Numeric key, optionally dot-separated")
    p.add_argument("--ddof", type=int, choices=(0, 1), default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-incomplete", action="store_true", help="Include incomplete evaluations")
    args = p.parse_args()
    try:
        result = aggregate(args.files, args.metric, args.ddof, allow_incomplete=args.allow_incomplete)
    except ValueError as exc:
        p.error(str(exc))
    if args.output.resolve() in {path.resolve() for path in args.files}:
        p.error("Output must differ from every input")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"n={result['n']} mean={result['mean']:.6g} std={result['std']:.6g}")


if __name__ == "__main__":
    main()
