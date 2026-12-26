import pytest

from ioi.puzzle import make_puzzle
from ioi.scoring import score

ANSWER = ["A", "B", "C"]


@pytest.mark.parametrize(
    "submitted, right, wrong, value",
    [
        (["A", "B", "C"], 3, 0, 1),  # perfect
        (["C", "A", "B"], 3, 0, 1),  # order doesn't matter
        (["A", "B"], 2, 0, 2 / 3),  # missing one costs nothing extra
        (["A", "B", "X"], 2, 1, 1 / 3),
        (["A", "X", "Y"], 1, 2, 0),  # would be -1, but never below 0
        (["A", "A", "A"], 1, 0, 1 / 3),  # repeats count once
        ([], 0, 0, 0),
    ],
)
def test_score(submitted, right, wrong, value):
    result = score(submitted, ANSWER)
    assert (result.right, result.wrong) == (right, wrong)
    assert result.value == pytest.approx(value)


def test_submitting_every_head_scores_zero():
    puzzle = make_puzzle(seed=0)
    result = score(list(puzzle.heads), puzzle.answer)
    assert (result.right, result.wrong, result.value) == (3, 113, 0)
