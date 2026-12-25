"""Break each of the 144 heads in turn. Which ones does the answer depend on?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ioi.dataset import TEMPLATES, make_prompts
from ioi.metrics import logit_diff, name_ids
from ioi.model import load_model
from ioi.patching import corrupted_head_outputs, run_patched

model = load_model()
prompts = make_prompts(n_pairs=50)
n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads

clean_total = 0.0
corrupted_total = 0.0
patched_total = torch.zeros(n_layers, n_heads)
for template_id in range(len(TEMPLATES)):
    batch = [p for p in prompts if p.template_id == template_id]
    ids = name_ids(model, batch)
    corrupted = corrupted_head_outputs(model, batch)
    clean_total += logit_diff(model([p.text for p in batch]), *ids).sum().item()
    corrupted_total += logit_diff(model([p.corrupted for p in batch]), *ids).sum().item()
    for layer in range(n_layers):
        for head in range(n_heads):
            logits, _ = run_patched(model, batch, [(layer, head)], corrupted)
            patched_total[layer, head] += logit_diff(logits, *ids).sum()

clean = clean_total / len(prompts)
change = patched_total / len(prompts) - clean
print(f"Clean logit diff: {clean:.2f}   corrupted: {corrupted_total / len(prompts):.2f}")

order = change.flatten().argsort().tolist()


def show(title: str, indices: list[int]) -> None:
    print(f"\n{title}")
    for i in indices:
        layer, head = divmod(i, n_heads)
        print(f"  {layer}.{head:<3} {change[layer, head]:+.2f}")


show("Breaking these hurts the answer most:", order[:12])
show("Breaking these helps the answer:", order[::-1][:5])
