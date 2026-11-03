"""The public scoring functions use the same final-answer implementation."""

import pytest

import dualmtp
from dualmtp import rewards
from dualmtp.rewards import final_answer


def test_public_scoring_exports():
    assert dualmtp.compute_score is rewards.compute_score is final_answer.compute_score
    assert rewards.score_answer is final_answer.score_answer
    assert rewards.extract_final_answer is final_answer.extract_final_answer


@pytest.mark.parametrize('response, reference, expected', [
    (r'\boxed{\frac{1}{2}}', '0.5', 1.0),
    (r'\boxed{q+p}', 'p+q', 1.0),
    (r'\boxed{7}', '3', 0.0),
    ('Intermediate value: 3. Final answer: 7', '3', 0.0),
    ('', '3', 0.0),
])
def test_public_scoring(response, reference, expected):
    assert rewards.score_answer(response, reference)['correct'] == bool(expected)
    assert dualmtp.compute_score(response, reference) == expected


def test_public_extraction():
    assert rewards.extract_final_answer(r'\boxed{\frac{1}{2}}') == (r'\frac{1}{2}', 'box')
