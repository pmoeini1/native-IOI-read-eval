"""Saving a puzzle as files the LLM can open with NumPy.

    weights.npz   the matrices
    heads.json    each head's ID, its row in the matrices, and its layer
    tokens.json   which token each row of the token matrices belongs to

The answer and the original head numbers are never written here.
"""

import json
import random
import re
from functools import cache
from pathlib import Path

import numpy as np
import torch
from transformer_lens import HookedTransformer

from ioi.names import NAMES
from ioi.puzzle import SENTENCE, Puzzle


def common_words(model: HookedTransformer, max_glued: float = 0.05) -> list[str]:
    """Common tokens that are whole words, not pieces like " signific".

    A piece is usually followed by more letters (" signific" + "ant"), and a whole
    word by a space or punctuation. So we ask GPT-2 what it expects next.
    """
    vocab = [model.to_string([i]) for i in range(model.cfg.d_vocab)]
    # GPT-2 gives low IDs to common pieces of text.
    ids = [i for i in range(10_000) if re.fullmatch(r" [a-z]{3,}", vocab[i])]
    is_glued = torch.tensor([bool(re.match(r"[a-zA-Z]", text)) for text in vocab])
    words = []
    for start in range(0, len(ids), 400):
        batch = torch.tensor(ids[start : start + 400])
        tokens = torch.stack([torch.full_like(batch, model.tokenizer.bos_token_id), batch], dim=1)
        chance_glued = model(tokens)[:, -1].softmax(-1)[:, is_glued].sum(-1)
        words += [vocab[i] for i, chance in zip(batch.tolist(), chance_glued) if chance < max_glued]
    return words


@cache  # every puzzle uses the same tokens, so work them out once
def choose_tokens(model: HookedTransformer, n_tokens: int = 1000) -> list[str]:
    """The example sentence's tokens, plus names and common words, in random order.

    Mixing them means names don't stand out as a hint.
    """
    names = [" " + name for name in NAMES]
    needed = list(dict.fromkeys(names + model.to_str_tokens(SENTENCE, prepend_bos=False)))
    words = [word for word in common_words(model) if word not in needed]
    rng = random.Random(0)
    tokens = needed + rng.sample(words, n_tokens - len(needed))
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
