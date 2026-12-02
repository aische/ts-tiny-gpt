# Word similarity across layers

Saved from the Experiment Lab (2026-12-02T08:29:14.263Z). Checkpoint `checkpoints/shakespeare-baseline/step-002250` (step 2250). Rerun and check with `pnpm exp rerun experiments/lab-similarity/2026-12-02T08-29-14`.

## Configuration

```json
{
  "pairs": [
    [
      "king",
      "queen"
    ],
    [
      "father",
      "mother"
    ],
    [
      "day",
      "night"
    ],
    [
      "queen",
      "sword"
    ]
  ],
  "contexts": [
    "I saw the {w} today.",
    "O, the {w}!",
    "What is the {w}?"
  ],
  "baselineWordCount": 100,
  "randomPairs": 200,
  "seed": "lab-similarity",
  "neighbours": [
    "king",
    "love"
  ]
}
```

Cosine similarity of each pair (mean over the contexts), mean-centred, and its z-score against random pairs of frequent words at the same site.

| pair | hook_embed | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|
| king / queen | 0.62 (z 3.4) | 0.76 (z 2.4) | 0.76 (z 2.5) | 0.78 (z 2.7) | 0.77 (z 2.9) |
| father / mother | 0.53 (z 2.9) | 0.78 (z 2.5) | 0.81 (z 2.7) | 0.82 (z 2.9) | 0.83 (z 3.1) |
| day / night | 0.50 (z 2.7) | 0.68 (z 2.1) | 0.67 (z 2.3) | 0.70 (z 2.5) | 0.69 (z 2.6) |
| queen / sword | 0.34 (z 2.0) | 0.39 (z 1.6) | 0.42 (z 1.8) | 0.41 (z 1.9) | 0.41 (z 1.9) |

Random-pair baseline (raw cosine): hook_embed 0.07, L0 0.57, L1 0.61, L2 0.53, L3 0.33.

**Nearest embedding neighbours of "king"**: ` queen` 0.66, ` prince` 0.59, ` duke` 0.59, ` son` 0.52, ` foe` 0.52, ` crown` 0.51, ` deed` 0.50, ` father` 0.50, ` Henry` 0.50, ` people` 0.48

**Nearest embedding neighbours of "love"**: ` hate` 0.46, ` fear` 0.41, ` blood` 0.38, ` life` 0.38, ` heart` 0.38, ` name` 0.38, ` blame` 0.35, ` death` 0.34, ` use` 0.34, ` soul` 0.33
