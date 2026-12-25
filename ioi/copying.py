"""Copying test: if a head looks only at a name, does it raise that name's score?"""

import torch
from transformer_lens import HookedTransformer


def name_vectors(model: HookedTransformer, name_ids: torch.Tensor) -> torch.Tensor:
    """Each name as later heads see it: the residual stream after the first MLP.

    Returns [name, d_model]. Each name is run alone, after the start token.
    """
    start = torch.full_like(name_ids, model.tokenizer.bos_token_id)
    tokens = torch.stack([start, name_ids], dim=1)
    _, cache = model.run_with_cache(tokens, names_filter="blocks.0.hook_resid_post")
    return cache["blocks.0.hook_resid_post"][:, -1]


def copy_scores(
    model: HookedTransformer, name_ids: torch.Tensor, top_k: int = 5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fraction of names each head copies, and fraction it pushes down.

    A name counts as copied if its own score is among the top_k of the whole
    vocabulary, and as pushed down if it is among the bottom top_k.
    Returns two [layer, head] tensors.
    """
    vectors = name_vectors(model, name_ids)
    copied, pushed_down = [], []
    for layer in range(model.cfg.n_layers):
        x = model.blocks[layer].ln1(vectors)  # heads read through a LayerNorm
        # What each head writes if it looks only at the name: read (W_V), then write (W_O).
        written = torch.einsum("nm,hmd,hdo->nho", x, model.W_V[layer], model.W_O[layer])
        scores = written @ model.W_U  # [name, head, vocab]
        own = name_ids[:, None, None]
        copied.append((scores.topk(top_k).indices == own).any(-1).float().mean(0))
        pushed_down.append((scores.topk(top_k, largest=False).indices == own).any(-1).float().mean(0))
    return torch.stack(copied), torch.stack(pushed_down)
