"""Print where the important heads look from the last token."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ioi.attention import attention_from_end, name_positions
from ioi.dataset import TEMPLATES, make_prompts
from ioi.model import load_model

HEADS = {
    "push toward the right name": [(9, 9), (9, 6), (10, 0)],
    "push toward the wrong name": [(10, 7), (11, 10)],
    "smaller contributors from earlier layers": [(7, 9), (8, 10)],
}

model = load_model()
prompts = make_prompts(n_pairs=50)

# Average attention from END to each name, over all prompts.
to_name = {"IO": [], "S1": [], "S2": [], "first token": []}
for template_id in range(len(TEMPLATES)):
    batch = [p for p in prompts if p.template_id == template_id]
    attention = attention_from_end(model, batch)
    rows = torch.arange(len(batch))
    for name, pos in name_positions(model, batch).items():
        to_name[name].append(attention[rows, :, :, pos])
    to_name["first token"].append(attention[:, :, :, 0])
to_name = {name: torch.cat(parts).mean(0) for name, parts in to_name.items()}  # [layer, head]

print(f"{'head':<8}" + "".join(f"{name:>13}" for name in to_name) + f"{'elsewhere':>13}")
for group, heads in HEADS.items():
    print(f"-- {group}")
    for layer, head in heads:
        values = [to_name[name][layer, head].item() for name in to_name]
        cells = "".join(f"{v:>13.0%}" for v in values + [1 - sum(values)])
        print(f"{f'{layer}.{head}':<8}{cells}")

# One concrete prompt: the three tokens each head looks at most.
example = prompts[0]
tokens = model.to_str_tokens(example.text)
attention = attention_from_end(model, [example])[0]
print(f"\nExample: {example.text} -> {example.io}")
for heads in HEADS.values():
    for layer, head in heads:
        top = attention[layer, head].topk(3)
        looks = ", ".join(f"{tokens[i]!r} at {i} ({v:.0%})" for v, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"  {layer}.{head:<3} {looks}")
