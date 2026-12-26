# native-IOI-read-eval

Can an LLM work out what the attention heads in GPT-2 small do from their weights alone, without running the model?

The eval uses the indirect object identification (IOI) circuit. Given "When Mary and John went to the store, John gave a drink to", GPT-2 small predicts " Mary".

## Credits

- The circuit and the head roles come from Wang et al. (2022), [Interpretability in the Wild](https://arxiv.org/abs/2211.00593). This repo does not rediscover them.
