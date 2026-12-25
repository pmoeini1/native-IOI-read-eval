"""Step 0 checkpoint: GPT-2 small loads and does IOI on one prompt."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ioi.model import load_model

PROMPT = "When Mary and John went to the store, John gave a drink to"
IO, S = " Mary", " John"


def main() -> None:
    model = load_model()
    cfg = model.cfg
    print(f"Loaded {cfg.model_name}: {cfg.n_layers} layers x {cfg.n_heads} heads, d_model={cfg.d_model}")

    for name in (IO, S):
        assert len(model.to_str_tokens(name, prepend_bos=False)) == 1, f"{name!r} is not a single token"

    logits = model(PROMPT)[0, -1]
    top = logits.topk(5).indices
    print("Top 5 next tokens:", [model.to_string(t) for t in top])

    io_id, s_id = model.to_single_token(IO), model.to_single_token(S)
    logit_diff = (logits[io_id] - logits[s_id]).item()
    print(f"Logit diff (IO - S): {logit_diff:.3f}")

    assert model.to_string(top[0]) == IO, "Top prediction is not the indirect object"
    assert logit_diff > 0
    print("Sanity check passed.")


if __name__ == "__main__":
    main()
