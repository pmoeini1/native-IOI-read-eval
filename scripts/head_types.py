"""Sort the early heads by what they look at in random repeated text."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ioi.head_types import head_type_scores
from ioi.model import load_model

# The paper's labels, to compare against our scores.
PAPER = {
    "previous": [(2, 2), (4, 11)],
    "duplicate": [(0, 1), (0, 10), (3, 0)],
    "induction": [(5, 5), (5, 8), (5, 9), (6, 9)],
}

model = load_model()
scores = head_type_scores(model)

print(f"{'head':<8}" + "".join(f"{name:>12}" for name in scores))
for role, heads in PAPER.items():
    print(f"-- paper says: {role}")
    for layer, head in heads:
        print(f"{f'{layer}.{head}':<8}" + "".join(f"{s[layer, head]:>12.0%}" for s in scores.values()))
print("-- average of all 144 heads")
print(" " * 8 + "".join(f"{s.mean():>12.0%}" for s in scores.values()))

for name, s in scores.items():
    ranked = [divmod(i, model.cfg.n_heads) for i in s.flatten().argsort(descending=True).tolist()]
    print(f"\nTop {name} heads: " + ", ".join(f"{l}.{h} ({s[l, h]:.0%})" for l, h in ranked[:8]))
