"""Part A of path patching: does the freeze stop later heads from reacting?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ioi.dataset import TEMPLATES, make_prompts
from ioi.metrics import logit_diff, name_ids
from ioi.model import load_model
from ioi.path_patching import head_outputs, run_with_broken_heads

EXPERIMENTS = {
    "nothing": [],
    "5.5": [(5, 5)],
    "7.3, 7.9, 8.6, 8.10": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "9.9": [(9, 9)],
}

model = load_model()
prompts = make_prompts(n_pairs=50)
batches = []
for template_id in range(len(TEMPLATES)):
    batch = [p for p in prompts if p.template_id == template_id]
    texts = [p.text for p in batch]
    clean, corrupted = head_outputs(model, texts), head_outputs(model, [p.corrupted for p in batch])
    batches.append((texts, name_ids(model, batch), clean, corrupted, model(texts)))

print(f"{'broken heads':<22}{'freeze':<9}{'logit diff':>11}{'other heads that reacted':>27}")
for label, broken in EXPERIMENTS.items():
    for freeze in (False, True):
        diffs = []
        reacted = torch.zeros(model.cfg.n_layers, model.cfg.n_heads, dtype=torch.bool)
        for texts, ids, clean, corrupted, normal_logits in batches:
            logits, used = run_with_broken_heads(model, texts, broken, clean, corrupted, freeze)
            diffs.append(logit_diff(logits, *ids))
            for layer in range(model.cfg.n_layers):
                name = f"blocks.{layer}.attn.hook_z"
                change = (used[name] - clean[name]).abs().amax((0, 1, 3))  # one number per head
                reacted[layer] |= change > 1e-3
            if not broken:
                assert (logits - normal_logits).abs().max() < 1e-2, "The hooks changed a normal run"
        for layer, head in broken:
            assert reacted[layer, head], "A broken head still gave its clean output"
            reacted[layer, head] = False
        if freeze:
            assert not reacted.any(), "A frozen head reacted"
        print(f"{label:<22}{'on' if freeze else 'off':<9}{torch.cat(diffs).mean():>11.2f}{reacted.sum():>27}")

print("\nAll freeze checks passed.")
