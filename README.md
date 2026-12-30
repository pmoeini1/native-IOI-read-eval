# native-IOI-read-eval

Can an LLM work out what the attention heads in GPT-2 small do from their weights alone, without running the model?

The eval uses the indirect object identification (IOI) circuit. Given "When Mary and John went to the store, John gave a drink to", GPT-2 small predicts " Mary".

The LLM's job is to find the name movers: the heads that look back at the right name and copy it into the prediction. The paper lists three, 9.9, 9.6 and 10.0 (layer.head).

## Setup

### Making a puzzle

GPT-2 small has 144 heads, 12 in each of its 12 layers. Each puzzle keeps 116 of them:

1. **Remove the 8 backup name movers.** These heads act so much like name movers that marking them wrong would be unfair.
2. **Remove 20 random heads** from the 118 that aren't in the paper's circuit. This changes which heads are present from puzzle to puzzle. The rest of the circuit always stays, including the negative name movers.
3. **Shuffle the heads within each layer and renumber them**, so head 9.9 might become `L9_H01`. An LLM that remembers the head numbers from the paper can't just submit them. Numbering has no gaps, so it doesn't show which heads were removed.

Layer numbers stay visible. The puzzle number is the random seed, so the same puzzle can always be made again.

### What the LLM gets

- **Head weights:** the query, key, value and output matrices of all 116 heads.
- **Token vectors:** embeddings and output vectors for 1,000 tokens, a shuffled mix of 104 first names, common words and the words of the example sentence. It also gets each token's vector after GPT-2's first layer, which is closer to what later heads read. We computed these by running the model on each token alone.
- **Position embeddings.**
- **Instructions:** what a name mover does, what each file holds, the turn limit and the scoring rules. The example sentence is "While Rachel and Peter were cleaning the garage, Peter passed a hammer to". The [full prompt](ioi/instructions.md) also warns that attention patterns worked out from these files may be wrong for later heads.

It isn't told how many name movers there are, that some of the missing heads are backups, or that the task comes from a paper.

### Running it

The eval runs on [Inspect](https://inspect.aisi.org.uk/), with models called through OpenRouter. The LLM writes Python in a Docker container that has NumPy and the puzzle files, but no internet and no copy of GPT-2. It gets 10 turns, including the one it uses to submit, and is told how many are left after each one. It can submit only once, and running out of turns scores 0.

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
