"""Scoring a submission: +1 per correct head, -1/4 per wrong head, never below 0.

A small penalty gives partial credit to an LLM that finds some name movers among
several wrong picks. Submitting nothing or every head still scores 0.
"""

from dataclasses import dataclass

WRONG_PENALTY = 0.25  # the instructions state this too, so change both together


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
    points = max(0, right - WRONG_PENALTY * wrong)
    return Score(right, wrong, points / len(correct))
