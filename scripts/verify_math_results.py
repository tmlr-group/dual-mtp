"""Verify new capped math outputs and their journal without running inference."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from dualmtp.rewards import SCORING_PROTOCOL, score_answer


def verify_results(source, journal, expected_questions):
    raw, journal_raw = Path(source).read_bytes(), Path(journal).read_bytes()
    payload = json.loads(raw)
    summary, rows = payload['summary'], payload['results']
    metadata = summary['metadata']
    if summary.get('status') != 'complete' or summary.get('failed_samples') != 0:
        raise ValueError('A completed, error-free evaluation is required')
    if metadata.get('scoring_protocol') != SCORING_PROTOCOL:
        raise ValueError('Scoring protocol must be final-answer')
    if metadata.get('budget_unit') != 'generated_tokens' or not 1 <= metadata['max_gen_len'] <= 2048:
        raise ValueError('Expected a capped generated-token evaluation')
    if len(rows) != expected_questions or {row['index'] for row in rows} != set(range(expected_questions)):
        raise ValueError('Incomplete or duplicate question indices')
    if rows != [json.loads(line) for line in journal_raw.decode('utf-8').splitlines()]:
        raise ValueError('Journal and final results differ')
    statuses, correct = Counter(), 0
    for row in rows:
        ids = row['token_ids']
        if ('error' in row or not isinstance(ids, list)
                or any(type(t) is not int or t < 0 for t in ids)
                or row['tokens'] != len(ids) or len(ids) > metadata['max_gen_len']):
            raise ValueError(f"Invalid token record at index {row['index']}")
        score = score_answer(row['full_response'], row['ground_truth'])
        if row['correct'] != score['correct'] or row['model_answer'] != score['answer']:
            raise ValueError(f"Score or extracted answer mismatch at index {row['index']}")
        statuses[score['status']] += 1
        correct += int(score['correct'])
    accuracy = correct / expected_questions * 100
    if (summary['results']['total_questions'] != expected_questions
            or summary['results']['evaluated'] != expected_questions
            or summary['results'].get('correct') != correct
            or not math.isclose(summary['results']['accuracy'], accuracy, abs_tol=1e-10)):
        raise ValueError('Summary does not match the per-question results')
    return dict(status='pass', questions=len(rows), correct=correct, accuracy=accuracy,
                scoring_protocol=SCORING_PROTOCOL, max_tokens=max(row['tokens'] for row in rows),
                answer_statuses=dict(statuses), results_sha256=hashlib.sha256(raw).hexdigest(),
                journal_sha256=hashlib.sha256(journal_raw).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--expected-questions', type=int, choices=(500, 1319), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify_results(args.input, args.journal or args.input.parent/'per_question.jsonl',
                            args.expected_questions)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
