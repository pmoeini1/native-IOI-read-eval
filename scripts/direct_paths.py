"""Part B of path patching: each head's direct path to the answer, compared with DLA."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ioi.attribution import direct_logit_attribution
from ioi.dataset import TEMPLATES, make_prompts
from ioi.metrics import logit_diff, name_ids
from ioi.model import load_model
from ioi.path_patching import direct_path_effects, head_outputs, run_with_broken_heads

CHECK_HEADS = [(0, 1), (5, 5), (8, 6), (9, 9), (10, 7), (11, 10)]

model = load_model()
prompts = make_prompts(n_pairs=50)
batches = [[p for p in prompts if p.template_id == t] for t in range(len(TEMPLATES))]

start = time.time()
broken_by_batch = [direct_path_effects(model, batch) for batch in batches]
print(f"Measured all 144 direct paths in {time.time() - start:.1f}s")

# The shortcut must agree with the full frozen run from part A.
batch = batches[0]
texts = [p.text for p in batch]
clean, corrupted = head_outputs(model, texts), head_outputs(model, [p.corrupted for p in batch])
for layer, head in CHECK_HEADS:
    logits, _ = run_with_broken_heads(model, texts, [(layer, head)], clean, corrupted, freeze=True)
    gap = (logit_diff(logits, *name_ids(model, batch)) - broken_by_batch[0][:, layer, head]).abs().max()
    assert gap < 1e-2, f"Shortcut disagrees with the full run for {layer}.{head} by {gap:.4f}"
print(f"Shortcut matches the full frozen run on {len(CHECK_HEADS)} heads")

dla, _, actual = (torch.cat(x) for x in zip(*[direct_logit_attribution(model, b) for b in batches]))
dla = dla.mean(0)
change = torch.cat(broken_by_batch).mean(0) - actual.mean()  # [layer, head]

# Breaking a helpful head lowers the answer, so the change should be about minus DLA.
correlation = torch.corrcoef(torch.stack([-change.flatten(), dla.flatten()]))[0, 1]
print(f"Correlation between DLA and the drop from breaking: {correlation:.3f}")

order = change.flatten().argsort().tolist()


def show(title: str, indices: list[int]) -> None:
    print(f"\n{title}\n{'head':<8}{'change':>8}{'DLA':>8}")
    for i in indices:
        layer, head = divmod(i, model.cfg.n_heads)
        print(f"{f'{layer}.{head}':<8}{change[layer, head]:>+8.2f}{dla[layer, head]:>+8.2f}")


show("Breaking the direct path hurts most", order[:8])
show("Breaking the direct path helps most", order[::-1][:5])
