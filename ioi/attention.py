"""Where do heads look from the end of the prompt?"""

import torch
from transformer_lens import HookedTransformer

from ioi.dataset import IOIPrompt
from ioi.metrics import name_ids


def name_positions(model: HookedTransformer, prompts: list[IOIPrompt]) -> dict[str, torch.Tensor]:
    """Token positions of IO, S1 (first mention of S) and S2 (its repeat), per prompt."""
    tokens = model.to_tokens([p.text for p in prompts])
    io_ids, s_ids = name_ids(model, prompts)
    positions = {"IO": [], "S1": [], "S2": []}
    for row, io_id, s_id in zip(tokens, io_ids, s_ids):
        (io,) = (row == io_id).nonzero().flatten().tolist()
        s1, s2 = (row == s_id).nonzero().flatten().tolist()
        positions["IO"].append(io)
        positions["S1"].append(s1)
        positions["S2"].append(s2)
    return {name: torch.tensor(pos) for name, pos in positions.items()}


def attention_from_end(model: HookedTransformer, prompts: list[IOIPrompt]) -> torch.Tensor:
    """Attention paid by the last token. Prompts must be equal length.

    Returns [prompt, layer, head, position]. Each head's row sums to 1.
    """
    _, cache = model.run_with_cache(
        [p.text for p in prompts], names_filter=lambda name: name.endswith("hook_pattern")
    )
    # A pattern is [prompt, head, looking_from, looking_at]; keep looking_from = END.
    return torch.stack(
        [cache[f"blocks.{layer}.attn.hook_pattern"][:, :, -1] for layer in range(model.cfg.n_layers)],
        dim=1,
    )
