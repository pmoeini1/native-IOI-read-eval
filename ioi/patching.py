"""Activation patching: swap a head's output for the one it had on another prompt.

If the answer gets worse, the model was relying on what that head computed.
"""

from functools import partial

import torch
from transformer_lens import ActivationCache, HookedTransformer

from ioi.dataset import IOIPrompt

Head = tuple[int, int]  # (layer, head)


def corrupted_head_outputs(model: HookedTransformer, prompts: list[IOIPrompt]) -> ActivationCache:
    """Every head's output on the corrupted prompts."""
    _, cache = model.run_with_cache(
        [p.corrupted for p in prompts], names_filter=lambda name: name.endswith("hook_z")
    )
    return cache


def _swap_heads(z: torch.Tensor, hook, heads: list[int], corrupted: ActivationCache) -> torch.Tensor:
    # z is [prompt, position, head, d_head]
    z[:, :, heads] = corrupted[hook.name][:, :, heads]
    return z


def run_patched(
    model: HookedTransformer,
    prompts: list[IOIPrompt],
    heads: list[Head],
    corrupted: ActivationCache,
) -> tuple[torch.Tensor, ActivationCache]:
    """Run the clean prompts with the given heads' outputs swapped, at every position.

    Later layers see the swapped outputs and react to them. Returns the logits
    and every head's attention pattern. Prompts must be equal length.
    """
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)
    hooks = [
        (f"blocks.{layer}.attn.hook_z", partial(_swap_heads, heads=hs, corrupted=corrupted))
        for layer, hs in by_layer.items()
    ]
    with model.hooks(fwd_hooks=hooks):
        return model.run_with_cache(
            [p.text for p in prompts], names_filter=lambda name: name.endswith("hook_pattern")
        )
