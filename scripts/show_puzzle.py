"""Print part of one puzzle, then check 20 of them."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ioi.puzzle import CIRCUIT, make_puzzle

puzzle = make_puzzle(seed=0)
print(f"Puzzle 0 has {len(puzzle.heads)} heads. Layers 9 and 10:")
for new_id, (layer, head) in puzzle.heads.items():
    if layer in (9, 10):
        mark = "  <- name mover" if new_id in puzzle.answer else ""
        print(f"  {new_id} is really {layer}.{head}{mark}")

puzzles = [make_puzzle(seed) for seed in range(20)]
backups = set(CIRCUIT["backup_name_mover"])
must_stay = {head for heads in CIRCUIT.values() for head in heads} - backups
for p in puzzles:
    originals = list(p.heads.values())
    assert len(originals) == len(set(originals)) == 144 - 8 - 20
    assert must_stay <= set(originals), "A circuit head was pruned"
    assert not backups & set(originals), "A backup name mover was left in"
    assert {p.heads[new_id] for new_id in p.answer} == set(CIRCUIT["name_mover"])
    assert all(new_id.startswith(f"L{layer}_") for new_id, (layer, _) in p.heads.items())
    assert make_puzzle(p.seed) == p, "The same seed gave a different puzzle"
assert len({tuple(p.heads.values()) for p in puzzles}) == 20, "Two puzzles are identical"
print("\nAll 20 puzzles passed the checks. Correct answers for the first 5:")
for p in puzzles[:5]:
    print(f"  puzzle {p.seed}: {', '.join(p.answer)}")
