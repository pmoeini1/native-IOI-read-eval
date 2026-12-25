"""Which heads directly push the model toward (or away from) the right name?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ioi.attribution import direct_logit_attribution
from ioi.dataset import TEMPLATES, make_prompts
from ioi.model import load_model

model = load_model()
prompts = make_prompts(n_pairs=50)

results = []
for template_id in range(len(TEMPLATES)):
    batch = [p for p in prompts if p.template_id == template_id]
    results.append(direct_logit_attribution(model, batch))
heads, other, actual = (torch.cat(parts) for parts in zip(*results))

error = (heads.sum((1, 2)) + other - actual).abs().max().item()
print(f"Largest gap between summed parts and real logit diff: {error:.5f}")
assert error < 1e-2, "The parts do not add up, so the attribution is wrong"

print(f"\nReal logit diff:        {actual.mean():.2f}")
print(f"  from all 144 heads:   {heads.sum((1, 2)).mean():.2f}")
print(f"  from everything else: {other.mean():.2f}")

mean = heads.mean(0)  # [layer, head]
order = mean.flatten().argsort(descending=True).tolist()


def show(title: str, indices: list[int]) -> None:
    print(f"\n{title}")
    for i in indices:
        layer, head = divmod(i, model.cfg.n_heads)
        print(f"  {layer}.{head:<3} {mean[layer, head]:+.2f}")


show("Push toward the right name:", order[:8])
show("Push toward the wrong name:", order[::-1][:5])
print(f"\nHeads with |contribution| > 0.1: {(mean.abs() > 0.1).sum().item()} of {mean.numel()}")

print("\nSum of heads in each layer:")
for layer, total in enumerate(mean.sum(1).tolist()):
    print(f"  layer {layer:<2} {total:+.2f}")
