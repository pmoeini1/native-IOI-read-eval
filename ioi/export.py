"""Saving a puzzle as files the LLM can open with NumPy.

    weights.npz   the matrices
    heads.json    each head's ID, its row in the matrices, and its layer
    tokens.json   which token each row of the token matrices belongs to

The answer and the original head numbers are never written here.
"""

import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from transformer_lens import HookedTransformer

from ioi.dataset import MORE_NAMES, NAMES
from ioi.puzzle import Puzzle


def choose_tokens(model: HookedTransformer, n_tokens: int = 1000) -> list[str]:
    """Names mixed with common words, in random order, so names don't stand out as a hint."""
    names = [" " + name for name in dict.fromkeys(NAMES + MORE_NAMES)]
    # GPT-2 gives low IDs to common pieces of text. Keep whole lowercase words.
    common = [model.to_string([i]) for i in range(10_000)]
    words = [text for text in common if re.fullmatch(r" [a-z]{3,}", text)]
    rng = random.Random(0)
    tokens = names + rng.sample(words, n_tokens - len(names))
    rng.shuffle(tokens)
    return tokens


def vectors_after_layer_0(model: HookedTransformer, token_ids: torch.Tensor) -> torch.Tensor:
    """Each token as later heads see it, after GPT-2's first layer has changed it.

    Each token is run alone, after the start token. Returns [token, 768].
    """
    start = torch.full_like(token_ids, model.tokenizer.bos_token_id)
    tokens = torch.stack([start, token_ids], dim=1)
    _, cache = model.run_with_cache(tokens, names_filter="blocks.0.hook_resid_post")
    return cache["blocks.0.hook_resid_post"][:, -1]

def export_puzzle(model: HookedTransformer, puzzle: Puzzle, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    originals = list(puzzle.heads.values())
    layers = [layer for layer, _ in originals]
    numbers = [head for _, head in originals]
    tokens = choose_tokens(model)
    token_ids = torch.tensor([model.to_single_token(token) for token in tokens])

    arrays = {
        # Indexing with (layers, numbers) copies the matrices out in the puzzle's order.
        "W_Q": model.W_Q[layers, numbers],  # [head, 768, 64]
        "W_K": model.W_K[layers, numbers],  # [head, 768, 64]
        "W_V": model.W_V[layers, numbers],  # [head, 768, 64]
        "W_O": model.W_O[layers, numbers],  # [head, 64, 768]
        "W_E": model.W_E[token_ids],  # [token, 768], raw embeddings
        "W_E_after_layer_0": vectors_after_layer_0(model, token_ids),  # [token, 768], what later layers read
        "W_U": model.W_U[:, token_ids],  # [768, token]
        "W_pos": model.W_pos,  # [position, 768]
    }
    np.savez(folder / "weights.npz", **{name: a.numpy().astype(np.float32) for name, a in arrays.items()})

    heads = [{"id": id_, "index": i, "layer": layers[i]} for i, id_ in enumerate(puzzle.heads)]
    (folder / "heads.json").write_text(json.dumps(heads, indent=1), encoding="utf-8")
    (folder / "tokens.json").write_text(json.dumps(tokens), encoding="utf-8")
