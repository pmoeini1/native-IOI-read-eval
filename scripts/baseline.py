"""Does GPT-2 small actually do IOI on our prompts?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ioi.dataset import TEMPLATES, make_prompts
from ioi.metrics import logit_diff, name_ids
from ioi.model import load_model

model = load_model()
prompts = make_prompts(n_pairs=50)

# Run one template at a time: its prompts are all the same length, so no padding.
diffs = torch.zeros(len(prompts))
for template_id in range(len(TEMPLATES)):
    idx = [i for i, p in enumerate(prompts) if p.template_id == template_id]
    batch = [prompts[i] for i in idx]
    logits = model([p.text for p in batch])
    diffs[idx] = logit_diff(logits, *name_ids(model, batch))


def report(label: str, mask: list[bool]) -> None:
    d = diffs[torch.tensor(mask)]
    print(f"{label:<12} n={len(d):<4} mean logit diff={d.mean():.2f}   IO beats S: {(d > 0).float().mean():.0%}")


report("all", [True] * len(prompts))
for order in ("ABBA", "BABA"):
    report(order, [p.order == order for p in prompts])
for template_id in range(len(TEMPLATES)):
    report(f"template {template_id}", [p.template_id == template_id for p in prompts])

worst = diffs.argmin().item()
print(f"\nHardest prompt ({diffs[worst]:.2f}): {prompts[worst].text} -> {prompts[worst].io}")
