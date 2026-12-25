"""Which heads copy the name they read, and which push it down?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ioi.copying import copy_scores
from ioi.dataset import NAMES
from ioi.model import load_model

MORE_NAMES = """
Adam Alan Alex Amy Andrew Andy Anthony Arthur Ben Bill Bob Brian Carl Charles Chris
Christine Daniel Dan Donald Edward Elizabeth Eric Frank Fred Gary George Grace Greg
Harry Helen Henry Ian Jack Jacob Jane Jason Jeff Jennifer Jessica Jim Joe Jonathan
Joseph Josh Julia Justin Karen Keith Kelly Kevin Kim Larry Lee Linda Louis Lucy
Maria Martin Matt Matthew Max Michelle Mike Nancy Nick Patrick Peter Philip Rachel
Ray Rebecca Richard Rick Roger Ryan Sam Scott Sean Simon Stephen Steve Steven Susan
Thomas Tim Tony Victoria William
""".split()

HEADS = {
    "name movers": [(9, 9), (9, 6), (10, 0)],
    "negative name movers": [(10, 7), (11, 10)],
    "S-inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
}

model = load_model()
candidates = list(dict.fromkeys(NAMES + MORE_NAMES))
# prepend_bos=False, or the start token would make every name look like two tokens
encoded = [model.to_tokens(" " + name, prepend_bos=False)[0] for name in candidates]
name_ids = torch.stack([ids[0] for ids in encoded if len(ids) == 1])
print(f"Testing {len(name_ids)} single-token names (skipped {len(candidates) - len(name_ids)})")

copied, pushed_down = copy_scores(model, name_ids)

print(f"\n{'head':<8}{'copies':>10}{'pushes down':>14}")
for role, heads in HEADS.items():
    print(f"-- {role}")
    for layer, head in heads:
        print(f"{f'{layer}.{head}':<8}{copied[layer, head]:>10.0%}{pushed_down[layer, head]:>14.0%}")
print("-- average of all 144 heads")
print(f"{'':<8}{copied.mean():>10.0%}{pushed_down.mean():>14.0%}")

for title, scores in [("Copies at least half the names", copied), ("Pushes down at least half", pushed_down)]:
    ranked = [divmod(i, model.cfg.n_heads) for i in scores.flatten().argsort(descending=True).tolist()]
    found = [f"{l}.{h} ({scores[l, h]:.0%})" for l, h in ranked if scores[l, h] >= 0.5]
    print(f"\n{title}: {len(found)} heads\n  " + ", ".join(found))
