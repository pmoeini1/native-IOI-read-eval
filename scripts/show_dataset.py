"""Print a few IOI prompts and check them against GPT-2's tokenizer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

from ioi.dataset import NAMES, OBJECTS, PLACES, TEMPLATES, make_prompts

tokenizer = AutoTokenizer.from_pretrained("gpt2")

for word in NAMES + PLACES + OBJECTS:
    n_tokens = len(tokenizer.encode(" " + word))
    assert n_tokens == 1, f"{word!r} is {n_tokens} tokens, expected 1"
print("Every name, place and object is a single token.")

prompts = make_prompts(n_pairs=50)
for p in prompts[:6]:
    print(f"[{p.order}] {p.text} -> {p.io}")

for template_id in range(len(TEMPLATES)):
    lengths = {len(tokenizer.encode(p.text)) for p in prompts if p.template_id == template_id}
    assert len(lengths) == 1, f"template {template_id} has mixed lengths {lengths}"
    print(f"Template {template_id}: every prompt is {lengths.pop()} tokens")
