# Sparse autoencoder on blocks.3.mlp.hook_post

2048 features (4× the 512 neurons), trained on 102,944 training-split tokens for 6 epochs (600 steps of 1024, λ = 1, lr 0.01). Evaluated on all 38,540 validation tokens.

## Reconstruction and sparsity

| | |
|---|---|
| variance explained | 80.4% |
| active features per token (L0) | 45.1 of 2048 |
| dead features (never active on validation) | 95 (4.6%) |
| dense features (active on > 10% of tokens) | 215 |

Firing frequency: never: 95 · < 0.01%: 471 · 0.01–0.1%: 909 · 0.1–1%: 165 · 1–10%: 193 · ≥ 10%: 215.

## Loss recovered

Next-token loss on validation text with the layer's MLP activations replaced:

| activations | loss |
|---|---|
| original | 4.1527 |
| SAE reconstruction | 4.1714 |
| mean (every token the same) | 4.4547 |
| zero | 4.4371 |

Loss recovered: **93.8%** against mean ablation, 93.4% against zero ablation.

## Features against single neurons

Token purity: the share of a unit's top 20 activations on validation text that fall on the single most common token among them (units active on fewer than 20 tokens left out).

| | units | mean | median | ≥ 90% one token | ≤ 50% one token |
|---|---|---|---|---|---|
| neurons | 509 | 0.393 | 0.35 | 6.9% | 77.8% |
| SAE features | 681 | 0.589 | 0.55 | 30.2% | 46.8% |

Purity is a crude proxy: a feature that tracks one token is easy to read but not the only kind of interpretable feature, and a context feature (e.g. "inside a speaker name") can be clear yet span many tokens.

## Case study: neuron L3N264 and the features that write to it

**L3N264** · fires on 16.82% of tokens · max 6.636 · purity 1  
top tokens: `TRANIO` 6.027, `GREMIO` 5.454, `LUCENTIO` 5.27, `LO` 5.151, `INA` 4.996  
- 6.636: `…enture madly on a desperate mart.\n\n[TRANIO]:\n'…`  
- 6.528: `…That I have fondly flatter'd her withal.\n\n[TRANIO]:\nAnd…`  
- 6.505: `… choked you with an argosy?\n\n[TRANIO]:\nG…`

The features whose decoder direction has the largest entry for this neuron:

**F120** · fires on 13.13% of tokens · max 15.422 · purity 0.95  
top tokens: `LO` 11.414, `OS` 11.308, `TRANIO` 10.219, `INA` 9.857, `PETRUCHIO` 9.338  
- 15.422: `…, weigh\nOur sorrow with our comfort.\n\nA[LO]NSO…`  
- 15.395: `…on to\ntheir queen.\n\nGONZA[LO]:\nNot…`  
- 15.193: `… not doubt\nHe came alive to land.\n\nA[LO]NSO…`  
(weight on N264: 0.877)

**F865** · fires on 10.70% of tokens · max 13.771 · purity 0.8  
top tokens: `TRANIO` 11.165, `GREMIO` 10.495, `LUCENTIO` 10.26, `TH` 9.058, `IS` 8.816  
- 13.771: `… she'll see thee\nhang'd first.\n\n[TRANIO]:\nIs…`  
- 13.738: `…gers at the Pegasus.\n\n[TRANIO]:\n'…`  
- 13.557: `… bid Bianca farewell for\never and a day.\n\n[LUCENTIO]:\nH…`  
(weight on N264: 0.444)

**F549** · fires on 1.48% of tokens · max 2.731 · purity 0.4  
top tokens: ` spo` 0.964, `N` 0.759, `CA` 0.617, `ON` 0.552, ` gentlemen` 0.549  
- 2.731: `…\n\nGREMIO:\nBut thine doth fry.\n[S]kipp…`  
- 1.98: `… it at your daughter's marriage?\n\nALON[S]O:\n…`  
- 1.966: `…-born--not honour'd with\nA human[ sha]pe.\n…`  
(weight on N264: 0.318)

**F242** · fires on 4.88% of tokens · max 4.478 · purity 0.85  
top tokens: `IAN` 2.636, `ON` 2.532, `IS` 1.27, `OS` 1.175, `CA` 1.113  
- 4.478: `… Gregory, Philip?\n\n[AL]L SER…`  
- 4.222: `… brought to such a silly pass!\n\nB[IAN]CA:\n…`  
- 3.929: `…ing upon thy head.\n\nSEBAST[IAN]:\nWhat…`  
(weight on N264: 0.318)

## Randomly chosen examples (seed "sae-examples")

### Features

**F273** · fires on 0.00% of tokens · max 0.072 · purity –  
top tokens: ` were` 0.002, `\n` 0, ` ` 0, `!` 0, `'` 0  
writes mostly to neurons N260 (0.15), N49 (0.122), N362 (0.121), N103 (-0.118), N39 (-0.117)  
- 0.072: `…LO:\nThat our garments, being, as they[ were], dren…`  
- 0: `…\n[GREMIO]:\nGood…`  
- 0: `…\nGREMIO[:]\nGood morrow…`

**F277** · fires on 0.04% of tokens · max 1.148 · purity –  
top tokens: `D` 0.037, `ool` 0.027, `aint` 0.026, ` D` 0.024, `ay` 0.001  
writes mostly to neurons N255 (0.157), N128 (0.14), N260 (0.135), N192 (0.131), N380 (0.117)  
- 1.148: `…\nTo this most patient, sweet and virtuous wife:\n[D]ine with my…`  
- 1.085: `… had, no doubt, some noble creature in her,\n[D]ash'd all…`  
- 0.698: `… and\nMy strong imagination sees a crown\n[D]ropping…`

**F415** · fires on 0.07% of tokens · max 0.63 · purity 0.8  
top tokens: `S` 0.008, `g` 0.003, `\n` 0.001, ` me` 0, ` ` 0  
writes mostly to neurons N427 (-0.149), N404 (-0.143), N349 (-0.14), N231 (-0.135), N57 (0.126)  
- 0.63: `…\nADRIAN:\nCarthage?[\n]\nGONZ…`  
- 0.522: `… as you draw your bow.\nYou are welcome all.[\n]\nPETRUCHIO:…`  
- 0.41: `…IO:\nDo you not hear me speak?\n\n[S]EBA…`

**F579** · fires on 16.75% of tokens · max 10.58 · purity 0.55  
top tokens: `Shall` 4.15, `Will` 3.584, `of` 3.48, `To` 2.673, `And` 2.467  
writes mostly to neurons N434 (0.849), N497 (0.206), N51 (0.203), N128 (0.125), N325 (0.123)  
- 10.58: `… nay, what are you, sir? O immortal[\n]gods…`  
- 9.955: `… other languages, as the other\nin music[ and] mathem…`  
- 9.899: `… possible, friend Licio, that Mistress Bianca[\n]Doth fanc…`

**F625** · fires on 0.02% of tokens · max 0.507 · purity –  
top tokens: `v` 0.028, `g` 0.008, ` I` 0, `it` 0, `\n` 0  
writes mostly to neurons N80 (0.159), N99 (0.157), N317 (0.15), N9 (-0.147), N133 (0.146)  
- 0.507: `… wingdalls, sped with\nspa[v]ins, r…`  
- 0.453: `…, knife, gun, or need of any en[g]ine,\n…`  
- 0.108: `… of the eldest sister.\nThis liberty is all that[ I] request,\n…`

**F881** · fires on 17.87% of tokens · max 14.954 · purity 0.85  
top tokens: `O` 7.339, `Sir` 6.933, `For` 6.159, ` mar` 5.927, ` O` 5.802  
writes mostly to neurons N419 (0.712), N410 (0.413), N253 (0.232), N142 (0.16), N387 (0.152)  
- 14.954: `… does the world report that Kate doth limp?\n[O] slanderous world…`  
- 13.912: `… in a twink she won me to her love.\n[O], you are…`  
- 13.385: `…uts and sweeter than the kernels.\n[O], let me…`

**F899** · fires on 2.88% of tokens · max 13.872 · purity 1  
top tokens: `S` 7.406, ` S` 2.592, ` li` 2.15, `L` 1.989, `g` 1.421  
writes mostly to neurons N399 (0.399), N108 (0.195), N318 (-0.176), N250 (0.175), N499 (0.167)  
- 13.872: `…wheels strike. Then was this island--\n[S]ave for the…`  
- 13.669: `…'st me with the very name of meat:\n[S]orrow on thee…`  
- 12.637: `…I'll manacle thy neck and feet together:\n[S]ea-w…`

**F1184** · fires on 0.01% of tokens · max 0.17 · purity –  
top tokens: `g` 0.002, `As` 0.001, `p` 0.001, `,` 0, `\n` 0  
writes mostly to neurons N293 (0.153), N165 (0.138), N360 (0.137), N80 (0.133), N307 (-0.133)  
- 0.17: `… upon my brother\nAnd to my state grew stranger[,] being transport…`  
- 0.11: `….\n\nTRANIO:\nAnd is the bride and bride[g]room coming…`  
- 0.048: `…haniel, Gregory, Phili[p]?\n\n…`

### Neurons

**L3N73** · fires on 23.32% of tokens · max 3.628 · purity 0.5  
top tokens: ` w` 2.014, `z` 1.816, ` less` 1.545, ` ` 1.534, `gu` 1.507  
- 3.628: `… into Lucentio.\n\nLUCENTIO:\nLove[ wr]ought these m…`  
- 3.494: `…comed you withal?\n\nHORTENSIO:\nBut,[ wr]angling p…`  
- 3.474: `…IO:\nTemperance was a delicate[ w]ench.\n…`

**L3N133** · fires on 8.55% of tokens · max 2.928 · purity 0.5  
top tokens: ` o` 1.785, `--` 0.984, ` cra` 0.975, ` '` 0.97, `,--` 0.937  
- 2.928: `…\nWhy, sir, you know this is your wedding[-]day:\n…`  
- 2.886: `… house:\nMy father's bears more toward the market[-]place;\n…`  
- 2.836: `…LONSO:\nSo is the dear'st[ o]' the loss…`

**L3N234** · fires on 18.22% of tokens · max 3.728 · purity 0.75  
top tokens: `Tis` 1.899, `A` 1.888, ` bes` 1.755, ` no` 1.389, `The` 1.327  
- 3.728: `… am rough and woo not like a babe.\n\nB[A]PTIS…`  
- 3.476: `…: hence! make your best of it.\n\nK[A]THARINA…`  
- 3.329: `… for that which resteth in my choice:\nI am[ no] breech…`

**L3N338** · fires on 20.60% of tokens · max 3.811 · purity 1  
top tokens: `.` 1.559, ` ` 1.14, `R` 1.124, ` p` 0.968, ` your` 0.952  
- 3.811: `… drowsiness possesses them!\n\nANTONIO[:]\nIt is…`  
- 3.663: `…I'm out of patience.\n\nANTONIO[:]\nWe are…`  
- 3.654: `…:\nGod save his majesty!\n\nANTONIO[:]\nLong…`

**L3N353** · fires on 17.45% of tokens · max 2.978 · purity 0.3  
top tokens: ` an` 2.002, `ust` 1.977, ` pre` 1.891, ` big` 1.707, ` young` 1.563  
- 2.978: `… she is busy and she cannot come!\nIs that[ an] answer?\n…`  
- 2.841: `… worship is deceived; the gown is made\nJ[ust] as my master…`  
- 2.797: `…BAPTISTA:\nAy, that[ P]etruchio…`

**L3N371** · fires on 18.40% of tokens · max 3.157 · purity 0.2  
top tokens: ` canst` 2.294, ` dost` 2.285, ` Bi` 1.809, ` shalt` 1.777, ` thou` 1.329  
- 3.157: `…ARINA:\nNay, then,\nDo what thou[ canst], I will…`  
- 2.989: `… she.\n\nGRUMIO:\nAy; and that thou[ and] the proudest…`  
- 2.871: `…Thou hast. Where was she born? speak; tell[ me].\n\n…`

**L3N441** · fires on 11.19% of tokens · max 3.167 · purity 0.35  
top tokens: ` ro` 2.426, ` ex` 2.028, ` ag` 1.191, ` dis` 1.118, ` wast` 1.088  
- 3.167: `… he forth walked on his way:--\nOut, you[ ro]gue! you…`  
- 3.151: `… schoolmaster, made thee more profit\nThan other[ prin]cesses can…`  
- 3.15: `… so;\nFor I have bills for money by[ ex]change\nFrom…`

**L3N484** · fires on 12.08% of tokens · max 3.401 · purity 0.5  
top tokens: ` n` 1.538, ` t` 1.532, ` read` 1.204, ` est` 1.088, ` wh` 0.845  
- 3.401: `…p does\nwear his sting? In his[ t]ail.\n…`  
- 2.969: `…, and Petruchio is the master;\nThat[ t]eacheth…`  
- 2.906: `…! ho! boy!' and as much news as\nwill[ t]haw.…`

## Observations

**1. Sparse and faithful, but not perfect.**
- At about 45 active features per token (of 2,048), the SAE explains 80% of the activations' variance and keeps **94% of the next-token loss** when its reconstruction replaces the layer.
- Sparser settings lost much more. In the pilots, λ = 3 reached L0 ≈ 3 but kept only 38% of the loss.
- The cost of sparsity shows in the long tail: 95 features never fire on validation text, 1,380 fire on fewer than 0.1% of tokens, and 215 are dense (≥ 10% of tokens).

**2. The speaker-name neuron L3N264 splits into features by token position.**
- **The neuron** fires on speaker-name tokens: TRANIO, GREMIO and LUCENTIO, but also "LO" (GONZALO, ALONSO) and "INA" (KATHARINA). It's broader than the "*Shrew* speaker neuron" of 705, which only saw its top contexts (all TRANIO).
- **F120 is almost the neuron's own direction** (weight 0.88): speaker-name tokens of both plays, strongest on name endings ("LO", "OS").
- **F865** fires on whole-token *Shrew* names (TRANIO, GREMIO, LUCENTIO).
- **F242** fires on fragments from the middle of names ("IAN" in SEBASTIAN and BIANCA, "AL" in ALL).
- So the concept is kept, split by how the tokenizer cut the name: whole word, ending or middle. This resembles the *feature splitting* described in "Towards Monosemanticity". F549, the fourth, is weak (max 2.7) and mixed.

**3. Features separate what neurons mix.**
- **Token purity:** a median feature puts 55% of its top 20 activations on one token, a median neuron 35%. 30% of features are at least 90% one token, against 7% of neurons.
- **Examples in the feature store:**
  - a full stop ending a verse line (F282, followed by "\n" and a new line) is separate from a full stop ending a whole speech (F644, followed by "\n\n");
  - a colon ending a verse line (F1040);
  - the comma after "Ay" opening a speech (F1380);
  - a possessive opening a line (F20: My, Your, Thy, His).
- **"A capital letter starting a line"** appears as one feature per letter: F899 for "S" (verse lines like "Save", "Sorrow", and the speaker name SEBASTIAN), F277 for "D".

**4. The random sample keeps this honest.**
- Of the 8 random features, three or four are rare and barely active (F273, F625, F1184: max < 0.6), one is a weak fragment detector (F415), and two are dense mixtures (F579, F881: 17–18% of tokens).
- F899 and F277 are clean.
- The random neurons are mostly mixtures of sub-word fragments (L3N73, L3N353, L3N441, L3N484). A few are readable: L3N338 fires on the ":" after speaker names, and L3N371 on second-person verbs (canst, dost, shalt) after "thou".
- So the SAE makes many single-token and position features readable that no neuron isolates. But a fair share of its 2,048 features are rare or unclear at this size (4×, 600 steps, about 100k tokens).
