"""Loading GPT-2 small on CPU through TransformerLens."""

import torch
from transformer_lens import HookedTransformer

MODEL_NAME = "gpt2"  # GPT-2 small, 124M parameters


def load_model(name: str = MODEL_NAME, device: str = "cpu") -> HookedTransformer:
    """Load the model for analysis.

    The from_pretrained defaults fold LayerNorm weights into the following
    layers, center the residual-stream writing weights, and center the
    unembedding. That makes direct logit attribution cleaner later and does
    not change the model's predictions.
    """
    torch.set_grad_enabled(False)
    model = HookedTransformer.from_pretrained(
        name,
        device=device,
        fold_ln=True,
        center_writing_weights=True,
        center_unembed=True,
    )
    model.eval()
    return model
