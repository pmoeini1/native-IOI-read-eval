"""Scoring a submission: +1 per correct head, -1 per wrong head, never below 0."""

from dataclasses import dataclass


@dataclass
class Score:
    right: int
    wrong: int
    value: float  # from 0 (worst) to 1 (every name mover and nothing else)


def score(submitted: list[str], answer: list[str]) -> Score:
    picks = set(submitted)  # a set drops duplicates, so repeats don't count twice
    correct = set(answer)
    right = len(picks & correct)  # in both
    wrong = len(picks - correct)  # submitted, but not a name mover
    return Score(right, wrong, max(0, right - wrong) / len(correct))
