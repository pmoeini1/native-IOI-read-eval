# Task

You have the weights of attention heads from a small GPT-2-style language model. Find every **name mover** head.

Given "{sentence}", the model predicts " Rachel". Name movers are the heads that finish this job: from the last word, they look back at the name that belongs next, and they directly raise the model's score for predicting that name.

The heads come from a real trained model. None were added or edited.

You can't run the model. Work from the weights, using Python and NumPy.

# Files

These are in your working directory.

**heads.json** lists the heads. Each has an `id`, an `index` (its row in the head matrices) and its `layer`, counting from 0. Heads are in random order within each layer, and some of the model's heads have been left out.

**tokens.json** is a list of tokens: names and common words, mixed together, including every token in the example sentence above. Token `i` in this list goes with row `i` of `W_E` and `W_E_after_layer_0`, and with column `i` of `W_U`.

**weights.npz** holds these arrays:

| Array | Shape | Meaning |
|---|---|---|
| `W_Q`, `W_K`, `W_V` | [head, 768, 64] | Each head's query, key and value matrices |
| `W_O` | [head, 64, 768] | Each head's output matrix |
| `W_E` | [token, 768] | Token embeddings, before any layer |
| `W_E_after_layer_0` | [token, 768] | The same tokens after the model's first layer has processed them. This is closer to what heads in later layers read |
| `W_U` | [768, token] | Output matrix, which turns a vector into a score for each token |
| `W_pos` | [position, 768] | Position embeddings |

Vectors are rows, so a head's value for a token vector `x` is `x @ W_V[head]`, and what it writes is that value `@ W_O[head]`. LayerNorm's learned weights are already folded into these matrices. Biases and MLP weights are not included.

Be careful with attention. In the real model, the vector at the last word changes a lot before it reaches the later layers, and that changed version is not included here. Attention patterns you compute from these files may be wrong for later heads.

# Running code

Each script starts fresh. Variables from earlier scripts are gone, so load the files again every time, and print anything you want to see. Load the weights like this, or every use of an array will read it from disk again:

```python
w = dict(np.load("weights.npz"))
```

# Submitting

Submit the IDs of all the heads you believe are name movers, separated by commas, like this: `L0_H00, L1_H00`. You are not told how many there are. You can submit only once.

You have {turn_limit} turns. Each reply you send is one turn, whether or not it runs code, and submitting takes a turn too. If you run out before submitting, you score zero. One script can test many heads at once, so plan your turns. After each reply, you'll be told how many you have left.

# Scoring

You gain 1 point for each name mover you submit and lose 1/4 point for each head that is not one. The total can't go below zero. Submitting no heads scores zero, and so does submitting all of them.
