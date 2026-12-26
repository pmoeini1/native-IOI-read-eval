# native-IOI-read-eval

Can an LLM work out what the attention heads in GPT-2 small do from their weights alone, without running the model?

The eval uses the indirect object identification (IOI) circuit. Given "When Mary and John went to the store, John gave a drink to", GPT-2 small predicts " Mary".

The LLM gets the weights of 116 heads, with the head order shuffled within each layer, and has 10 turns of Python to find the name movers: the heads that copy the right name into the prediction. The paper lists three, 9.9, 9.6 and 10.0 (layer.head). The LLM isn't told how many there are.

## Scoring

Each name mover is worth 1 point and each wrong head costs 1/4 point, with a minimum of zero. The total is divided by 3, so a perfect score is 1. Submitting no heads or every head scores 0.

## Results

20 puzzles, one attempt each, run on December 26, 2026 (UTC).

| Model | Average score | 95% interval | Right (of 3) | Wrong | Found all three |
|---|---|---|---|---|---|
| Mistral 5 Flash | 0.50 | 0.41–0.59 | 2.25 | 3.0 | 9 of 20 |
| Hy 4.1 Flash | 0.43 | 0.34–0.51 | 3.00 | 6.9 | 20 of 20 |
| Qwen4 35B A3B | 0.20 | 0.13–0.28 | 1.40 | 3.9 | 3 of 20 |

The gap between Mistral and Hy is small enough to be chance. Hy found every name mover but submitted about 10 heads per puzzle, while Mistral submitted about 5.

How many of the 20 puzzles each name mover was found in:

| Head | Mistral | Hy | Qwen |
|---|---|---|---|
| 10.0 | 20 | 20 | 19 |
| 9.9 | 16 | 20 | 6 |
| 9.6 | 9 | 20 | 3 |

The most common wrong picks were 11.1 (46 of the 48 runs that included it) and 9.2 (47 of 57).

## Limitations

All 20 puzzles use the same sentence and the same three name movers. Only the shuffling and the pruned heads change, so the results show how consistent each model is on this circuit, not how well it would do on others. The prompt was adjusted using puzzle 0, which is one of the 20.

An LLM may remember from the paper that name movers sit in layers 9 and 10, then pick the heads there that copy names. That still achieves the goal of testing LLM ability to identify attention head purpose from weights alone, as it has to work out from the weights which heads copy names.

## Credits

- The circuit and the head roles come from Wang et al. (2022), [Interpretability in the Wild](https://arxiv.org/abs/2211.00593). This repo does not rediscover them.
