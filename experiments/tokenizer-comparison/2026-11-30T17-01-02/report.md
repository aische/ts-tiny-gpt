# Tokenizer comparison: 2026-11-30T17-01-02

- **Data:** `data/raw/tinyshakespeare.txt` (1,115,394 bytes). Train: first 90.0% (1,003,856 bytes); validation: the rest (111,538 bytes), cut at a line boundary.
- **Tokenizers:** byte-level BPE, GPT-2 pre-tokenizer, `<|endoftext|>` special token, trained on the train split only. One training run to 8,000 (2.0 s); smaller sizes are prefixes of its merge list.
- **Code:** `8be2048`

## Compression

| Vocab | Train tokens | Train bytes/token | Val tokens | Val bytes/token | Steps/epoch (16×128) |
| ----- | ------------ | ----------------- | ---------- | --------------- | -------------------- |
| 2,000 | 348,578      | 2.88              | 43,754     | 2.55            | 170                  |
| 4,000 | 308,665      | 3.25              | 38,540     | 2.89            | 151                  |
| 8,000 | 284,539      | 3.53              | 35,068     | 3.18            | 139                  |

## Rare tokens

Learned tokens are the merges (ids ≥ 256). "Rare" means used 1–4 times when the train split is encoded.

| Vocab | Learned tokens | Never used in train | Rare in train | Val tokens that are rare/unused in train |
| ----- | -------------- | ------------------- | ------------- | ---------------------------------------- |
| 2,000 | 1,743          | 102 (5.9%)          | 37 (2.1%)     | 0.2%                                     |
| 4,000 | 3,743          | 247 (6.6%)          | 209 (5.6%)    | 1.3%                                     |
| 8,000 | 7,743          | 641 (8.3%)          | 2,206 (28.5%) | 4.7%                                     |

## Model size and compute (spec model: d=128, 4 layers, d_ff=512, ctx 128)

| Vocab | Token embedding params | Total params | Embedding share | Train FLOPs/token | GFLOP per epoch |
| ----- | ---------------------- | ------------ | --------------- | ----------------- | --------------- |
| 2,000 | 256,000                | 1,065,728    | 24.0%           | 7.04 M            | 2,454           |
| 4,000 | 512,000                | 1,321,728    | 38.7%           | 8.58 M            | 2,647           |
| 8,000 | 1,024,000              | 1,833,728    | 55.8%           | 11.65 M           | 3,315           |

## Probe segmentations

Tokens separated by `·`; `␣` is a space, `↵` a newline.

| Probe                              | 2,000                                      | 4,000                                      | 8,000                                      |
| ---------------------------------- | ------------------------------------------ | ------------------------------------------ | ------------------------------------------ |
| `␣kingdom`                         | `␣king·dom`                                | `␣kingdom`                                 | `␣kingdom`                                 |
| `␣understanding`                   | `␣under·st·and·ing`                        | `␣understand·ing`                          | `␣understanding`                           |
| `␣Romeo`                           | `␣Romeo`                                   | `␣Romeo`                                   | `␣Romeo`                                   |
| `␣thou␣art`                        | `␣thou·␣art`                               | `␣thou·␣art`                               | `␣thou·␣art`                               |
| `␣wherefore`                       | `␣where·fore`                              | `␣wherefore`                               | `␣wherefore`                               |
| `␣Northumberland`                  | `␣Nor·th·umber·land`                       | `␣Northumberland`                          | `␣Northumberland`                          |
| `␣unfathomable`                    | `␣un·f·ath·om·able`                        | `␣unf·ath·om·able`                         | `␣unf·ath·om·able`                         |
| `␣smartphone`                      | `␣sm·art·p·h·one`                          | `␣sm·art·p·h·one`                          | `␣sm·art·p·h·one`                          |
| `ROMEO:↵Wherefore␣art␣thou␣Romeo?` | `ROMEO·:·↵·Where·fore·␣art·␣thou·␣Romeo·?` | `ROMEO·:·↵·Where·fore·␣art·␣thou·␣Romeo·?` | `ROMEO·:·↵·Where·fore·␣art·␣thou·␣Romeo·?` |

## Interpretation

**Compression gains shrink with size.** Going from 2k to 4k tokens cuts the training split from 348,578 to 308,665 tokens (−11%). Going from 4k to 8k cuts only another 8%. A 128-token context covers about 369 bytes of text at 2k, 416 at 4k and 452 at 8k, so the larger vocabulary barely lengthens what the model can see.

**Validation text compresses worse than training text at every size** (2.55 vs 2.88 bytes/token at 2k, 3.18 vs 3.53 at 8k). The tail of the file has plays and character names the merges were never fitted to. The gap is 10–12% at every size, so this is a property of the split, not of any one vocabulary.

**At 8k, a third of the vocabulary is barely trained.** 2,206 learned tokens (28.5%) occur fewer than 5 times in the training split and 641 (8.3%) never occur. They are intermediate merges absorbed by longer tokens. Those embedding rows get almost no gradient, yet they make up most of the model's parameters: at 8k, embeddings are 56% of all parameters. On validation text, 4.7% of tokens are such barely-trained ids, against 1.3% at 4k and 0.2% at 2k.

**A smaller vocabulary is cheaper per epoch despite producing more tokens.** The tied output layer costs 2·d·V FLOPs per token, so per-token cost falls faster than the token count rises: one epoch needs ~2,450 GFLOP at 2k, ~2,650 at 4k and ~3,320 at 8k (estimates from the D-11 formula, not measurements).

**For interpretability, 4k keeps the words we want to probe intact.** ` kingdom`, ` wherefore` and ` Northumberland` are single tokens at 4k but split at 2k (` king·dom`, ` where·fore`, ` Nor·th·umber·land`). ` understanding` is two tokens at 4k and four at 2k. Whole-word tokens make neuron and embedding analysis (Phases 7–8) much easier to read. Unseen words (` smartphone`, ` unfathomable`) fall back to subwords at every size. ` thou art` is always two tokens, because merges never cross pre-token boundaries.

## Recommendation

**Use a 4,000-token vocabulary for Tiny Shakespeare.** It keeps common words whole for interpretability. It has a modest rare-token problem (12% of learned tokens rare or unused, against 37% at 8k). It needs ~20% less compute per epoch than 8k, and makes a 1.32M-parameter model with 39% embeddings instead of 56%. Keep 8k for the larger mixed corpus (issue 903), where far more text backs each token.

These are tokenization statistics only. Which vocabulary gives the better _model_ can only be settled by training, comparing validation loss in bits per byte (issue 903).
