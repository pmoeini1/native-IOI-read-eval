"""If the S-inhibition heads break, do the name movers still find the right name?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ioi.attention import name_positions
from ioi.dataset import TEMPLATES, make_prompts
from ioi.metrics import logit_diff, name_ids
from ioi.model import load_model
from ioi.patching import corrupted_head_outputs, run_patched

EXPERIMENTS = {
    "nothing broken": [],
    "break 7.9, 8.10": [(7, 9), (8, 10)],
    "break 7.3, 7.9, 8.6, 8.10": [(7, 3), (7, 9), (8, 6), (8, 10)],
}
NAME_MOVERS = [(9, 9), (9, 6), (10, 0)]

model = load_model()
prompts = make_prompts(n_pairs=50)

for label, heads in EXPERIMENTS.items():
    diffs = []
    looks = {mover: {"IO": [], "S1": [], "S2": []} for mover in NAME_MOVERS}
    for template_id in range(len(TEMPLATES)):
        batch = [p for p in prompts if p.template_id == template_id]
        corrupted = corrupted_head_outputs(model, batch)
        logits, cache = run_patched(model, batch, heads, corrupted)
        diffs.append(logit_diff(logits, *name_ids(model, batch)))
        rows = torch.arange(len(batch))
        for name, pos in name_positions(model, batch).items():
            for layer, head in NAME_MOVERS:
                pattern = cache[f"blocks.{layer}.attn.hook_pattern"]
                looks[layer, head][name].append(pattern[rows, head, -1, pos])

    d = torch.cat(diffs)
    print(f"\n{label}: logit diff {d.mean():.2f}, right name wins {(d > 0).float().mean():.0%}")
    for (layer, head), by_name in looks.items():
        cells = "  ".join(f"{name} {torch.cat(v).mean():.0%}" for name, v in by_name.items())
        print(f"  {layer}.{head} looks at: {cells}")
