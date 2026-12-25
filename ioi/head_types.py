"""What does each head look at in random repeated text?

We use random tokens written twice, like "cat blue run | cat blue run". There is
no meaning to use, so a head can only rely on position and repetition.
From the second "blue":

    previous token   looks at the token just before              (second "cat")
    duplicate token  looks at the earlier copy of itself         (first "blue")
    induction        looks at the token after the earlier copy   (first "run")
"""

import torch
from transformer_lens import HookedTransformer


def head_type_scores(
    model: HookedTransformer, half_len: int = 50, n_sequences: int = 20, seed: int = 0
) -> dict[str, torch.Tensor]:
    """Average attention each head pays to each kind of target. Each is [layer, head]."""
    rng = torch.Generator().manual_seed(seed)
    half = torch.randint(0, model.tokenizer.vocab_size, (n_sequences, half_len), generator=rng)
    start = torch.full((n_sequences, 1), model.tokenizer.bos_token_id)
    tokens = torch.cat([start, half, half], dim=1)
    _, cache = model.run_with_cache(tokens, names_filter=lambda name: name.endswith("hook_pattern"))

    # Look from every token in the second copy.
    looking_from = torch.arange(half_len + 1, 2 * half_len + 1)
    looking_at = {
        "previous": looking_from - 1,
        "duplicate": looking_from - half_len,
        "induction": looking_from - half_len + 1,
    }
    patterns = torch.stack(
        [cache[f"blocks.{layer}.attn.hook_pattern"] for layer in range(model.cfg.n_layers)]
    )  # [layer, sequence, head, looking_from, looking_at]
    return {
        name: patterns[:, :, :, looking_from, target].mean((1, 3))
        for name, target in looking_at.items()
    }
