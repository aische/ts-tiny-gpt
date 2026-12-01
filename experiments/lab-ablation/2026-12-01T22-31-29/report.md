# Ablation: neuron 264 of layer 3 (mean)

Saved from the Experiment Lab (2026-12-01T22:31:29.286Z). Checkpoint `checkpoints/shakespeare-baseline/step-002250` (step 2250). Rerun and check with `pnpm exp rerun experiments/lab-ablation/2026-12-01T22-31-29`.

## Configuration

```json
{
  "prompt": "I pray you, sir, what is the matter?\n\nBIONDELLO",
  "layer": 3,
  "component": "neurons",
  "indices": [
    264
  ],
  "mode": "mean",
  "targets": [
    ":"
  ],
  "generation": {
    "maxNewTokens": 60,
    "temperature": 0.8,
    "topK": 40,
    "seed": 1
  },
  "meanBatches": 2
}
```

## Next token after the prompt

KL(base ‖ ablated) = 0.1903 nats; the most likely token did not change.

| target | p base | p ablated | rank base | rank ablated |
|---|---|---|---|---|
| `:` | 87.44% | 59.88% | 1 | 1 |

| token | p base | p ablated |
|---|---|---|
| `:` | 87.44% | 59.88% |
| `U` | 7.18% | 18.83% |
| `V` | 1.47% | 6.66% |
| `E` | 0.91% | 3.47% |
| `o` | 0.17% | 1.25% |
| ` M` | 0.45% | 0.99% |
| `L` | 0.15% | 0.40% |
| `O` | 0.06% | 0.28% |
| `ARD` | 0.09% | 0.29% |
| `T` | 0.10% | 0.28% |

## Generation (seed 1)

The first 4 of 60 tokens are the same.

**Without ablation**

> I pray you, sir, what is the matter?
> 
> BIONDELLO:
> I have to do a scracian lay, if you
> would speak, not to be one of you'ld nor pity.
> 
> LUCENTIO:
> I will but I; you may not to my hand:
> And I will not have a stale but my heart,
> 

**With ablation**

> I pray you, sir, what is the matter?
> 
> BIONDELLO:
> I have the king, and I desireth not so
> I never heard, my goodness shall be a good
> Of any more.
> 
> MARCIUS:
> O, you have
> From off
> Of his pastion.
> 
> MARCIUS:
> I am glad to look to see
