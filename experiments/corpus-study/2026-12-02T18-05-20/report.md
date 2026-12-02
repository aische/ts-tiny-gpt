# Tokenizer and scaling study on the Gutenberg corpus

Every run: 5.0M training tokens (2,442 steps of 16 × 128), the Shakespeare baseline's hyperparameters, the WebAssembly SIMD backend (scripts/corpus-runs.sh). The corpus: 62 public-domain books from Project Gutenberg (scripts/corpus/gutenberg.json); 56 train, 6 held out for validation (detective, novel, children's, science fiction, play, essays).

The final checkpoint of each run is evaluated on the whole validation split. Loss is given in **bits per byte** of validation text, comparable across vocabularies (nats per token are not: a larger vocabulary spends fewer tokens on the same text).

## All runs

| run | vocab | layers | d_model | params | non-embedding | training FLOPs | time | val loss (nats/token) | bits/byte |
|---|---|---|---|---|---|---|---|---|---|
| gb-2k-L4-d128 | 2k | 4 | 128 | 1,065,728 | 793,344 | 35T | 48 min | 4.0189 | **1.9457** |
| gb-4k-L4-d128 | 4k | 4 | 128 | 1,321,728 | 793,344 | 43T | 41 min | 4.3335 | **1.8840** |
| gb-8k-L4-d128 | 8k | 4 | 128 | 1,833,728 | 793,344 | 58T | 88 min | 4.6266 | **1.8517** |
| gb-4k-L2-d128 | 4k | 2 | 128 | 925,184 | 396,800 | 29T | 27 min | 4.3932 | **1.9099** |
| gb-4k-L6-d128 | 4k | 6 | 128 | 1,718,272 | 1,189,888 | 57T | 55 min | 4.3120 | **1.8746** |
| gb-4k-L4-d64 | 4k | 4 | 64 | 464,256 | 200,064 | 16T | 21 min | 4.5528 | **1.9793** |
| gb-4k-L4-d192 | 4k | 4 | 192 | 2,572,416 | 1,779,840 | 82T | 86 min | 4.2607 | **1.8523** |

## Tokenizer: 2k, 4k and 8k vocabulary at the same model

| vocab | bytes per token | params | nats/token | bits/byte |
|---|---|---|---|---|
| 2k | 2.98 | 1,065,728 | 4.0189 | **1.9457** |
| 4k | 3.32 | 1,321,728 | 4.3335 | **1.8840** |
| 8k | 3.60 | 1,833,728 | 4.6266 | **1.8517** |

Note: the context window is 128 *tokens*, so a larger vocabulary also sees more text per prediction; and a larger vocabulary has more embedding parameters (the model is otherwise identical).

## Scaling: depth and width at vocabulary 4k

![bits per byte against parameters](params.svg)

![bits per byte against training compute](compute.svg)

| | params | training FLOPs | bits/byte |
|---|---|---|---|
| 2 layers, d_model 128 | 925,184 | 29T | 1.9099 |
| 4 layers, d_model 128 | 1,321,728 | 43T | 1.8840 |
| 6 layers, d_model 128 | 1,718,272 | 57T | 1.8746 |
| 4 layers, d_model 64 | 464,256 | 16T | 1.9793 |
| 4 layers, d_model 192 | 2,572,416 | 82T | 1.8523 |

## During training

![validation bits per byte during training](curves.svg)

Curves use the evaluations made during training, on the first validation tokens only (the start of the first held-out book), so they are noisier and not on the same text as the tables.

## Observations

**1. A larger vocabulary is better per byte, with diminishing returns.**
- **Bits per byte:** 1.946 (2k), 1.884 (4k), 1.852 (8k). Going 2k → 4k gains 0.062; 4k → 8k gains 0.032.
- **Nats per token rank the other way round:** 4.02, 4.33, 4.63. That's because a larger vocabulary packs more text into each token. This is why the study compares in bits per byte.
- **Three confounds come with the vocabulary**, so "the tokenizer is better" isn't the whole explanation:
  - **More text per run:** a fixed token budget isn't a fixed text budget. 5.0M tokens are 14.9 MB of text at 2k, 16.6 MB at 4k and 18.0 MB at 8k. The 8k model trained on 21% more text than the 2k model.
  - **More context:** the 128-token window covers about 380 bytes at 2k and 460 at 8k.
  - **More parameters and compute:** the embedding and LM head grow with the vocabulary. The 8k model has 1.83M parameters and needs 58T FLOPs; the 4k model has 1.32M and needs 43T.
- **The 8k vocabulary is still a good use of compute.** At about the same FLOPs (57–58T), the 8k model (1.852) beats the 6-layer 4k model (1.875). It matches the 192-wide model (1.852), which needs 82T. This confirms D-10's guess: 2k–4k suits Tiny Shakespeare's 0.3M tokens, and 8k suits a corpus of millions.

**2. Width helps more than depth.**

| at vocabulary 4k | params | bits per byte |
|---|---|---|
| width 64 → 128 → 192 (4 layers) | 0.46M → 1.32M → 2.57M | 1.979 → 1.884 → 1.852 |
| depth 2 → 4 → 6 (d_model 128) | 0.93M → 1.32M → 1.72M | 1.910 → 1.884 → 1.875 |

- **Depth shows diminishing returns:** 2 → 4 layers gains 0.026, 4 → 6 only 0.009.
- **The two axes against non-embedding parameters:** both lie close to one curve, about 0.04 bits per byte per doubling. Two layers do somewhat better than that curve; six layers do slightly worse.
- **So at this size,** what matters is the parameter count, and adding layers beyond four is the weakest way to add parameters.

**3. Every model is undertrained, and the bigger ones the most.**
- **Less than one pass over the training split:** 5.0M tokens are 0.51 (2k), 0.57 (4k) and 0.63 (8k) epochs.
- **Tokens per parameter:** 2–11 here, far below the roughly 20 that is compute-optimal by the Chinchilla rule of thumb.
- **All curves are still falling at the end** (curves.svg), the 192-wide model most steeply.
- **So the gaps in this study are a lower bound:** with more tokens the larger models would very likely pull further ahead. Five million tokens is the budget a laptop allows here (about 40–90 minutes per run).

**4. The training-time curves sit lower than the tables.**
- During training, evaluation covers only the first 41k validation tokens, the start of *The Adventures of Sherlock Holmes*. It ends at 1.75–1.89 bits per byte.
- On the full validation split the same models score 1.85–1.98.
- **So the six held-out books differ in difficulty,** and Holmes is easier for these models than the average. The ordering of the runs is the same in both.

**5. Ignore the "time" column when comparing runs.**
- It is wall-clock training time. Runs 2 and 3 partly ran on battery in Low Power Mode, and runs were stopped and resumed around laptop sleeps.
- **Training FLOPs are the comparable cost measure.**

**Comparison with the Shakespeare model:**
- **Same architecture and budget:** the 4k / 4-layer / d_model 128 run has the same architecture as the Shakespeare baseline (507) and about the same token budget (5.0M against 4.6M).
- **Losses can't be compared across corpora,** in bits per byte or otherwise.
- **What did change is what the model learned:** see the similarity, ablation and steering records of the same checkpoint (`experiments/{similarity,ablation,steering}/2026-12-02T18-*`).
