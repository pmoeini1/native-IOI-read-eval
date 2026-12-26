"""Export puzzles and check that the files hold the right matrices.

    python scripts/export_puzzle.py        exports puzzle 0
    python scripts/export_puzzle.py 20     exports puzzles 0 to 19
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from ioi.export import export_puzzle
from ioi.model import load_model
from ioi.puzzle import make_puzzle

n_puzzles = int(sys.argv[1]) if len(sys.argv) > 1 else 1
model = load_model()
originals = {name: getattr(model, name).numpy() for name in ("W_Q", "W_K", "W_V", "W_O")}

for seed in range(n_puzzles):
    puzzle = make_puzzle(seed)
    folder = ROOT / "outputs" / f"puzzle_{seed:02d}"
    export_puzzle(model, puzzle, folder)

    weights = dict(np.load(folder / "weights.npz"))
    heads = json.loads((folder / "heads.json").read_text(encoding="utf-8"))
    assert [h["id"] for h in heads] == list(puzzle.heads), "Heads are missing or out of order"
    assert all(set(h) == {"id", "index", "layer"} for h in heads), "heads.json holds something extra"
    for h, (layer, number) in zip(heads, puzzle.heads.values()):
        for name, original in originals.items():
            assert np.array_equal(weights[name][h["index"]], original[layer, number]), f"Wrong {name} for {h['id']}"
    print(f"{folder.name}: {len(heads)} heads, every matrix matches the right original head", flush=True)
