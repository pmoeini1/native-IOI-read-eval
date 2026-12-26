"""Export puzzle 0 and check that the files hold the right matrices."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from ioi.export import export_puzzle
from ioi.model import load_model
from ioi.puzzle import make_puzzle

model = load_model()
puzzle = make_puzzle(seed=0)
folder = ROOT / "outputs" / "puzzle_00"
export_puzzle(model, puzzle, folder)

print(f"Wrote {folder.relative_to(ROOT)}:")
for file in sorted(folder.iterdir()):
    print(f"  {file.name:<13} {file.stat().st_size / 1e6:>6.1f} MB")

weights = dict(np.load(folder / "weights.npz"))
heads = json.loads((folder / "heads.json").read_text(encoding="utf-8"))
print("\nArrays: " + ", ".join(f"{name} {a.shape}" for name, a in weights.items()))

for h, (layer, number) in zip(heads, puzzle.heads.values()):
    for name in ("W_Q", "W_K", "W_V", "W_O"):
        original = getattr(model, name)[layer, number].numpy()
        assert np.array_equal(weights[name][h["index"]], original), f"Wrong {name} for {h['id']}"
assert all(set(h) == {"id", "index", "layer"} for h in heads), "heads.json holds something extra"
print("\nEvery exported matrix matches the right original head.")
