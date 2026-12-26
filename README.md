# native-IOI-read-eval

Can an LLM work out what the attention heads in GPT-2 small do from their weights alone, without running the model?

The eval uses the indirect object identification (IOI) circuit. Given "When Mary and John went to the store, John gave a drink to", GPT-2 small predicts " Mary".

## Limitations

An LLM may remember from the paper that name movers sit in layers 9 and 10, then pick the heads there that copy names. That still achieves the goal of testing LLM ability to identify attention head purpose from weights alone, as it has to work out from the weights which heads copy names.

## Credits

- The circuit and the head roles come from Wang et al. (2022), [Interpretability in the Wild](https://arxiv.org/abs/2211.00593). This repo does not rediscover them.
