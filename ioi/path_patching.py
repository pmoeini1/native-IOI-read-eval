"""Path patching: change one connection between heads and hold the rest still.

Part A, the freeze. Normally, breaking a head makes every later head react.
Here we record all 144 head outputs on the clean prompts, then paste those
recordings back in during the run, so only the heads we choose can differ.
"""

from functools import partial

import torch
from transformer_lens import ActivationCache, HookedTransformer

from ioi.patching import Head


def head_outputs(model: HookedTransformer, texts: list[str]) -> ActivationCache:
    """Record every head's output. Texts must be equal length."""
    _, cache = model.run_with_cache(texts, names_filter=lambda name: name.endswith("hook_z"))
    return cache


def _set_heads(z: torch.Tensor, hook, broken: list[int], clean, corrupted, freeze: bool) -> torch.Tensor:
    # z is [prompt, position, head, d_head]
    new_z = (clean[hook.name] if freeze else z).clone()  # clone, so the recordings stay intact
    new_z[:, :, broken] = corrupted[hook.name][:, :, broken]
    return new_z


def run_with_broken_heads(
    model: HookedTransformer,
    texts: list[str],
    broken: list[Head],
    clean: ActivationCache,
    corrupted: ActivationCache,
    freeze: bool = True,
) -> tuple[torch.Tensor, ActivationCache]:
    """Run the clean texts with some heads giving their corrupted output.

    freeze=True:  every other head repeats its clean output, whatever it reads.
    freeze=False: later heads react as usual, like ordinary activation patching.

    MLPs are never frozen, following the paper: they count as part of the path
    between two heads. Returns the logits and the head outputs actually used.
    """
    hooks = []
    for layer in range(model.cfg.n_layers):
        in_layer = [h for l, h in broken if l == layer]
        hook = partial(_set_heads, broken=in_layer, clean=clean, corrupted=corrupted, freeze=freeze)
        hooks.append((f"blocks.{layer}.attn.hook_z", hook))
    with model.hooks(fwd_hooks=hooks):
        return model.run_with_cache(texts, names_filter=lambda name: name.endswith("hook_z"))
