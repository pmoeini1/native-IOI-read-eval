"""Direct logit attribution: how much does each part of the model push the answer?

The final residual stream is a sum of everything the model wrote into it:
embeddings + every head's output + every MLP's output + constant biases.
The logit difference is (almost) a dot product with that sum, so it can be
split into one number per part.
"""

import torch
from transformer_lens import HookedTransformer

from ioi.dataset import IOIPrompt
from ioi.metrics import logit_diff, name_ids

CACHED = ("hook_embed", "hook_pos_embed", "attn.hook_z", "hook_mlp_out", "ln_final.hook_scale")


def direct_logit_attribution(
    model: HookedTransformer, prompts: list[IOIPrompt]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split each prompt's logit difference into parts. Prompts must be equal length.

    Returns:
        heads: [prompt, layer, head] contribution of each attention head
        other: [prompt] everything else (embeddings, MLPs, biases)
        actual: [prompt] the real logit difference, which heads + other should equal
    """
    logits, cache = model.run_with_cache(
        [p.text for p in prompts], names_filter=lambda name: name.endswith(CACHED)
    )
    io_ids, s_ids = name_ids(model, prompts)
    actual = logit_diff(logits, io_ids, s_ids)

    # The direction in the residual stream that means "IO rather than S".
    direction = (model.W_U[:, io_ids] - model.W_U[:, s_ids]).T  # [prompt, d_model]

    # The final LayerNorm divides by a scale. Use the real one from this run.
    scale = cache["ln_final.hook_scale"][:, -1]  # [prompt, 1]
    direction = direction / scale

    heads = []
    other = ((cache["hook_embed"] + cache["hook_pos_embed"])[:, -1] * direction).sum(-1)
    for layer in range(model.cfg.n_layers):
        z = cache[f"blocks.{layer}.attn.hook_z"][:, -1]  # [prompt, head, d_head]
        # W_O turns each head's small output into what it writes to the residual stream.
        written = torch.einsum("phd,hdm->phm", z, model.W_O[layer])
        heads.append(torch.einsum("phm,pm->ph", written, direction))
        other += (cache[f"blocks.{layer}.hook_mlp_out"][:, -1] * direction).sum(-1)
        other += direction @ model.b_O[layer]
    other += model.b_U[io_ids] - model.b_U[s_ids]

    return torch.stack(heads, dim=1), other, actual
