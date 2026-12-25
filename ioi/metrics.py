"""Measuring how well the model does IOI."""

import torch
from transformer_lens import HookedTransformer

from ioi.dataset import IOIPrompt


def logit_diff(logits: torch.Tensor, io_ids: torch.Tensor, s_ids: torch.Tensor) -> torch.Tensor:
    """Score for the right name minus score for the repeated name, per prompt.

    logits has shape [batch, position, vocab]. Only the last position matters,
    because that is where the model predicts the next word.
    """
    last = logits[:, -1, :]
    rows = torch.arange(len(last))
    return last[rows, io_ids] - last[rows, s_ids]


def name_ids(model: HookedTransformer, prompts: list[IOIPrompt]) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids of the IO and S names, with the leading space they have in text."""
    io_ids = torch.tensor([model.to_single_token(" " + p.io) for p in prompts])
    s_ids = torch.tensor([model.to_single_token(" " + p.s) for p in prompts])
    return io_ids, s_ids
