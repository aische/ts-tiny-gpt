# Steering after block 1, scale 2

Saved from the Experiment Lab (2026-12-01T22:31:38.483Z). Checkpoint `checkpoints/shakespeare-baseline/step-002250` (step 2250). Rerun and check with `pnpm exp rerun experiments/lab-steering/2026-12-01T22-31-38`.

## Configuration

```json
{
  "layer": 1,
  "groupA": [
    "My love is sweet as summer breath.",
    "Thy gentle heart hath won my heart.",
    "I love thee more than words can tell.",
    "Sweet lady, my heart is thine."
  ],
  "groupB": [
    "To arms! The enemy is at the gate.",
    "Draw thy sword and fight, thou villain.",
    "The battle rages and the soldiers fall.",
    "Blood and death upon the bloody field."
  ],
  "scale": 2,
  "prompt": "\n",
  "generation": {
    "maxNewTokens": 60,
    "temperature": 0.8,
    "topK": 40,
    "seed": 1
  },
  "controlSeed": "lab-control"
}
```

Direction: mean of 4 texts (A) − mean of 4 texts (B) at `blocks.1.hook_resid_post`; norm 10.003, 58% of the typical activation norm (34.35) at this scale. The control is a random direction of the same norm.

## Next token after the prompt

| no steering | steered | random control |
|---|---|---|
| `\n` 23.36% | `\n` 25.58% | `\n` 21.95% |
| `And` 5.12% | `Than` 8.22% | `And` 5.79% |
| `I` 2.84% | `I` 6.87% | `But` 5.42% |
| `The` 2.25% | `To` 2.30% | `I` 2.23% |
| `To` 1.47% | `And` 2.15% | `A` 2.13% |
| `A` 1.45% | `But` 2.11% | `What` 1.98% |
| `But` 1.45% | `My` 1.80% | `To` 1.52% |
| `For` 1.18% | `She` 1.77% | `For` 1.27% |
| `My` 1.10% | `Thy` 1.31% | `My` 1.22% |
| `O` 1.08% | `LADY` 0.92% | `If` 1.16% |

## Generation (seed 1)

**No steering**

> 
> 
> LEONTES:
> I'll be so. What would I fear
> A ghostly!
> 
> PAULINA:
> I have thee still belie my lord:
> O, my heart, the resembler in'tiquity
> To block the more respected; but I'll

**Steered**

> 
> 
> LUCIO:
> 
> ISABELLA:
> I crave none.
> 
> 
> FLORIZEL:
> I am well; I.
> 
> She speaks my lord.
> Than I have my dearly.
> She speaks.
> 
> PAULINA:
> I have for me.
> Than than love north than

**Random control**

> 
> 
> JULIET:
> 
> JULIET:
> I humbly trust me hear my will serve me!
> 
> 
> Nurse, what, WIf God save the lady Lucio
> 
> But wheree'Gitted cousin, go and Saint Laurence' will Irake?
> 
> For what shall
