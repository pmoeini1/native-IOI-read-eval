"""Making puzzles: which heads the LLM sees, and what they are called.

A head is written (layer, head), so (9, 6) is head 9.6 in the paper.
"""

import random
from dataclasses import dataclass

Head = tuple[int, int]

N_LAYERS, N_HEADS = 12, 12

# The example in the instructions. GPT-2 predicts " Rachel" next.
SENTENCE = "While Rachel and Peter were cleaning the garage, Peter passed a hammer to"

# The circuit from Wang et al. (2022), "Interpretability in the Wild".
CIRCUIT: dict[str, list[Head]] = {
    "name_mover": [(9, 9), (9, 6), (10, 0)],
    "negative_name_mover": [(10, 7), (11, 10)],
    "backup_name_mover": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
    "s_inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "induction": [(5, 5), (5, 8), (5, 9), (6, 9)],
    "duplicate_token": [(0, 1), (0, 10), (3, 0)],
    "previous_token": [(2, 2), (4, 11)],
}


@dataclass
class Puzzle:
    seed: int
    heads: dict[str, Head]  # new ID -> original head. Never show this to the LLM.
    answer: list[str]  # new IDs of the name movers


def make_puzzle(seed: int, n_pruned: int = 20) -> Puzzle:
    """Pick and rename the heads for one puzzle. The same seed gives the same puzzle."""
    rng = random.Random(seed)
    all_heads = [(layer, head) for layer in range(N_LAYERS) for head in range(N_HEADS)]
    in_circuit = {head for heads in CIRCUIT.values() for head in heads}

    # Backups always go: they act so much like name movers that grading them is unfair.
    # The rest are picked at random from heads outside the circuit.
    irrelevant = [head for head in all_heads if head not in in_circuit]
    removed = set(CIRCUIT["backup_name_mover"]) | set(rng.sample(irrelevant, n_pruned))

    heads: dict[str, Head] = {}
    for layer in range(N_LAYERS):
        kept = [head for head in all_heads if head[0] == layer and head not in removed]
        rng.shuffle(kept)
        # Number them 0, 1, 2... so gaps don't reveal what was removed.
        for new_number, original in enumerate(kept):
            heads[f"L{layer}_H{new_number:02d}"] = original

    answer = [new_id for new_id, original in heads.items() if original in CIRCUIT["name_mover"]]
    return Puzzle(seed, heads, answer)
