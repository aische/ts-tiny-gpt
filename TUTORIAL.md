# TinyGPT Research Lab — Tutorial

A walkthrough from a clean checkout to trained checkpoints, text generation, and the browser tools that open the model up. The README lists every command; this guide shows how they fit together and what each lab panel is for.

You need **Node.js ≥ 24** and **pnpm** (the version in `package.json` → `packageManager`).

```sh
pnpm install
pnpm check      # typecheck + lint + tests — optional, but a good first smoke test
```

---

## 1. The mental model

Everything is built so you can **train on the CPU**, then **inspect the same weights** in the browser.

| Folder                | Role                                                             |
| --------------------- | ---------------------------------------------------------------- |
| `data/raw/`           | Downloaded source text                                           |
| `data/prepared/`      | Cleaned, tokenized train/val splits                              |
| `data/tokenizers/`    | Standalone BPE files (also embedded in datasets and checkpoints) |
| `runs/<name>/`        | Training config + live `metrics.jsonl`                           |
| `checkpoints/<name>/` | Saved models (`step-NNNNNN/`)                                    |
| `experiments/`        | Reproducible experiment records (JSON + report)                  |

Training and heavy batch experiments stay in the terminal (`pnpm train`, `pnpm exp`). The browser lab (`pnpm lab`) **reads** those folders; its only write is saving an Experiment Lab result as a new record.

The model runs in a **Web Worker**, so the UI stays responsive (watch the “UI frame gap” in the top bar — it should stay near ~16 ms while the worker computes).

---

## 2. First model: Tiny Shakespeare

This is the shortest path to something you can explore. The full baseline run takes about 80 minutes on a laptop; you can open the lab while it trains.

### 2.1 Fetch and prepare data

```sh
pnpm data:fetch
pnpm data:prep --input data/raw/tinyshakespeare.txt --vocab 4000
```

That writes `data/prepared/tinyshakespeare-4k/` with a tokenizer trained **only on the training split**, a 90/10 character split by default, and binary token files for train and val.

Peek at the tokenizer if you like (`$'…'` makes the shell turn `\n` into a real newline; `tok encode` takes the text literally):

```sh
pnpm tok encode --tok data/prepared/tinyshakespeare-4k/tokenizer.json $'ROMEO:\nBut soft'
pnpm tok inspect --tok data/prepared/tinyshakespeare-4k/tokenizer.json --file data/raw/tinyshakespeare.txt
```

### 2.2 Train

The baseline that reaches ~4.50 val loss (beats a count bigram at 5.07):

```sh
pnpm train \
  --data data/prepared/tinyshakespeare-4k \
  --run shakespeare-baseline \
  --steps 3000 \
  --warmup 100 \
  --lr 3e-3 \
  --eval-every 100 \
  --eval-batches all \
  --ckpt-every 250
```

What you get:

- `runs/shakespeare-baseline/config.json` and `metrics.jsonl`
- `checkpoints/shakespeare-baseline/step-000250/`, …, `step-003000/`

Validation loss is lowest at step 2,250 (`step-002250/`); the model overfits after that. The experiments below use that checkpoint by default.

Defaults without those flags: 2,000 steps, lr `3e-4`, 100 warmup steps, eval every 100 steps on 4 batches, checkpoint every 500. Model size defaults to 4 layers × 4 heads, `d_model = 128` (vocab size comes from the dataset). Change size with `--layers N` and `--d-model D` (`D` a multiple of 32; one head per 32 dimensions).

**Backends:** `--backend workers` (default) uses all CPU cores and matches single-thread `cpu` bit-for-bit. `--backend wasm` is faster (WebAssembly SIMD) but rounds slightly differently. `runs/<name>/config.json` records the backend; a resume uses `workers` unless you pass `--backend` again, so resume a `wasm` run with `--backend wasm` to keep it exact.

**Stop and resume:** Ctrl-C finishes the current step and saves a checkpoint; a second Ctrl-C aborts immediately. Continue with:

```sh
pnpm train --resume checkpoints/shakespeare-baseline
```

Resume keeps the original training schedule; you cannot change training hyperparameters mid-run (by design — resume matches an uninterrupted run).

**Shorter smoke run** (about two minutes; warmup must be shorter than the run, so lower it from the default 100):

```sh
pnpm train --data data/prepared/tinyshakespeare-4k --run smoke --steps 50 --warmup 5 --ckpt-every 25 --eval-every 25
```

### 2.3 Generate from the CLI

```sh
pnpm generate --ckpt checkpoints/shakespeare-baseline --prompt "ROMEO:\n"
pnpm generate --ckpt checkpoints/shakespeare-baseline --steps 250,1000,2250 --prompt "ROMEO:\n" --show-probs
```

Same sampling knobs as the lab: `--temp`, `--top-k`, `--top-p`, `--max`, `--seed`. Interactive mode: `--interactive` (then `:temp 0.5`, `:max 100`, `:quit`).

---

## 3. Open the browser lab

```sh
pnpm lab
```

Vite starts a local server and serves the UI plus HTTP access to `checkpoints/`, `runs/`, `experiments/`, and prepared datasets. Open the URL it prints (usually `http://localhost:5173`).

### Top bar and sidebar

1. **Checkpoint** — pick a run and step. The option list shows validation loss when known and marks the latest. The chosen path is remembered in `localStorage`.
2. **Status** — loading progress, errors, or parameter count once loaded.
3. **UI frame gap** — longest pause between animation frames in the last second; a check that inference stays off the main thread.
4. **Theme** — system / light / dark (sidebar footer).

Sections in the sidebar:

| Section            | Purpose                                                                 |
| ------------------ | ----------------------------------------------------------------------- |
| Model Explorer     | Architecture, activations, weight histograms, embedding PCA             |
| Text Generation    | Sampling with probability shading; up to 3 checkpoints side by side     |
| Attention Explorer | Per-head patterns, arcs, head-type summaries; jump to ablation          |
| Neuron Explorer    | Browse neuron/SAE sweeps, live probe, concept tests; jump to ablation   |
| Training Dashboard | Live loss curves while `pnpm train` is writing metrics                  |
| Run Comparison     | Overlay up to 8 runs (steps / tokens / time / FLOPs; nats or bits/byte) |
| Experiment Lab     | Ablation, steering, similarity; save records; browse past records       |

Load a checkpoint before using Model Explorer, Text Generation, Attention Explorer or Experiment Lab. The Neuron Explorer needs one only for its live probe and concept test. Training Dashboard and Run Comparison only need `runs/` (and optionally checkpoints).

---

## 4. Model Explorer

After loading a checkpoint you see parameter count, training step, validation loss, and geometry (layers × heads · d_model · d_ff).

**Architecture strip.** Click hook sites (embeddings, attention pattern / QKV / output, MLP pre/post, residual stream, …). The heatmap shows activations for the prompt you submit with **Record**. Attention-pattern sites get a causal mask (future keys blank) and a head tab when the tensor is per-head.

**Parameters.** Click any named tensor for a weight histogram and summary stats; the table shows how parameters are distributed across embeddings and blocks.

**Token embeddings.** All vocabulary rows of `wte` projected to 2-D PCA. Type a substring (e.g. `ing`) to highlight matching tokens — useful for seeing whether related spellings clustered.

Typical first look: open `blocks.0.attn.hook_pattern` with a short Romeo line, then jump to later layers and to `mlp.hook_post` for neuron-shaped activations.

---

## 5. Text Generation

1. Enter a prompt (default `ROMEO:\n`).
2. Adjust **temperature**, **top-k** (0 = off), **top-p**, **max tokens**, **seed**, and whether to stop at `<|endoftext|>`.
3. Click **Generate**. Tokens stream in; with “shade by probability” on, the less likely a token was, the stronger its blue background (bands at 0.5, 0.1 and 0.02).
4. Hover or click a token for its probability and the top-10 alternatives at that step.

**Compare checkpoints.** Use the two “compare with” dropdowns (or jump here from Run Comparison). Each column loads its own worker; all share the same prompt and seed so differences come from the weights. The controls default to the CLI's settings, so the same checkpoint, prompt and seed normally give the same text as `pnpm generate`. The lab computes with WebAssembly SIMD, which rounds slightly differently from the CLI's backends, so an occasional token can still differ.

---

## 6. Attention Explorer

Paste text (keep it under the model’s context length, usually 128 tokens) and click **Show attention**.

- Click a **token chip** to focus that position: arcs show where it reads; the heatmap can be clicked on a query row to change focus.
- Switch **layer** and **head** tabs for the full pattern matrix (rows = query, columns = key; upper triangle empty under causal masking).
- **Ablate this head** sends you to Experiment Lab with that layer/head and prompt filled in — the intended way to test whether a pattern you see actually matters for the next token or the continuation.

**Head summaries** averages over several passages (edit the batch text; paragraphs are separate examples). Columns:

- **previous ≈ 1** — a previous-token head: it reads the token just before
- **first ≈ 1** — attention sink on position 0
- **itself** — self-attention share
- **entropy** — focused vs diffuse

Treat patterns as hypotheses: attention shows _where_ a head reads, not _why_ the model said what it said. Confirm with ablation or steering.

---

## 7. Neuron Explorer

This panel needs a **neuron sweep** (and optionally an SAE) under `experiments/`. Sweep records in git lack their `.safetensors` store (it is gitignored), so the lab lists only sweeps whose store you have locally. You can produce them yourself (below), or download the stores from the `weights-2026-12-05` GitHub release (see *Trained weights* in the README).

### 7.1 Produce a sweep (CLI)

`--ckpt` takes a checkpoint directory (`step-NNNNNN`), not a run directory:

```sh
pnpm neuron-sweep --ckpt checkpoints/shakespeare-baseline/step-002250
# or: pnpm exp run neuron-sweep --ckpt checkpoints/shakespeare-baseline/step-002250
```

That takes about 15 seconds and records max/mean activations over validation tokens, top contexts, and token rankings into `experiments/neuron-sweep/<run-id>/`. The lab lists those records.

Optional sparse autoencoder on layer 3's MLP (about 10 minutes):

```sh
pnpm exp run sae --ckpt checkpoints/shakespeare-baseline/step-002250
```

It then appears in the explorer's sweep list as “SAE features”; each feature links to the neurons it writes to most (the links need a neuron sweep too).

### 7.2 In the UI

1. Pick a **sweep record** and a **layer**.
2. Colour the grid by max activation, fraction positive, mean, or std; click a cell.
3. The detail card shows histogram, top/bottom tokens by mean activation, and top activating contexts with the peak token shaded.
4. **Ablate in the Experiment Lab** deep-links ablation for that neuron.
5. **Live probe** — paste any text; the loaded checkpoint colours tokens by that neuron’s activation and lists the most active neurons per layer.
6. **Concept test** — supply positive/negative example lines and a statistic (max or mean) to score how selectively the neuron fires (with uncertainty).

Without a sweep the panel only tells you to run one; the live probe and concept test appear below a selected neuron, so they need a sweep as well as a loaded checkpoint. If the loaded checkpoint is not the one that was swept, a note offers to load the swept one.

---

## 8. Training Dashboard

Leave this open while training in another terminal. It polls `runs/<run>/metrics.jsonl` every 2 seconds (append-only reads, so a live run streams in).

You get:

- Progress (step, ETA, tokens/s)
- Loss chart (raw train, 25-step mean, validation dots)
- Learning rate, pre-clip gradient norm (with clip reference line), throughput
- Full config table and a checkpoint list with **Generate** / **Explore** shortcuts that load that step and switch section

Training is never started from the browser — only observed.

---

## 9. Run Comparison

Select up to **eight** runs (chips remember your selection). Curves overlay on:

- **x-axis:** steps, tokens seen, wall time, or estimated FLOPs
- **y-axis:** nats per token, or **bits per byte** when vocabularies or tokenizations differ (bits/byte is the honest default for cross-tokenizer comparisons)

Also shown: final metrics table, which config keys differ, warnings if a dataset changed since the run, and a button to open Text Generation with the latest checkpoints of the first three selected runs for a same-prompt bake-off.

Use this after several `pnpm train --run …` experiments (different lr, width, vocab, …). For a packaged multi-run study on Project Gutenberg, see §12.

---

## 10. Experiment Lab

Four tabs: **Ablation**, **Steering**, **Similarity**, **Records**. Forms persist in `localStorage`. Deep links from Attention / Neuron explorers land on Ablation with fields filled.

### Ablation

Zero or mean-ablate selected **neurons** or **heads** at a layer for one prompt. Results include KL to the intact next-token distribution, whether the top token changed, tracked target tokens’ probabilities/ranks, biggest probability shifts, and a side-by-side generation (divergences highlighted).

### Steering

Add a direction into the residual stream after a block: the mean activation of group A's texts minus group B's, times a scale (negative steers towards B). See how next-token probabilities and a fixed-seed generation shift; a random direction of the same norm runs alongside as the control.

### Similarity

Compare word pairs layer by layer: each word is placed in context sentences and the cosine similarity of its representations is measured at every layer, against random pairs of frequent words as the baseline. Nearest neighbours in the token embedding are listed too.

### Save and verify

After a run, **Save as record** writes `experiments/lab-ablation|lab-steering|lab-similarity/<id>/` (server fills hashes and git metadata). Then check the results in Node:

```sh
pnpm exp rerun experiments/lab-ablation/<id>
```

The CLI reuses the same pure functions and the recorded matmul numerics (`cpu` vs `wasm-simd`). Results are usually identical; when they are not, the rerun reports them as equal up to rounding, because browsers and Node can round `Math.exp` differently in the last bit.

**Records** tab browses all experiment folders; tick two records to compare their configurations and results.

---

## 11. CLI experiments worth knowing

```sh
pnpm exp list
```

| Name                                   | Shortcut / typical use                                            |
| -------------------------------------- | ----------------------------------------------------------------- |
| `tokenizer-comparison`                 | `pnpm exp:tokenizers` — BPE sizes on Tiny Shakespeare             |
| `training-report`                      | `pnpm exp:shakespeare` — charts/samples for a finished run        |
| `neuron-sweep`                         | `pnpm neuron-sweep` — activations store for the Neuron Explorer   |
| `similarity` / `ablation` / `steering` | Full offline studies (`pnpm exp:similarity`, …)                   |
| `lab-*`                                | Same probes as the UI; usually created by saving from the browser |
| `sae`                                  | Sparse autoencoder on an MLP layer                                |
| `corpus-study`                         | Multi-run Gutenberg comparison (see below)                        |

Common flags:

```sh
pnpm exp run ablation --ckpt checkpoints/shakespeare-baseline/step-002250 --set 'layers=[2]'
pnpm exp rerun experiments/ablation/<id>
pnpm exp rerun experiments/ablation/<id> --restore   # refill missing generated files only
```

`--ckpt` takes a checkpoint directory (`step-NNNNNN`), not a run directory; without it, the Shakespeare experiments use `checkpoints/shakespeare-baseline/step-002250`. `--set key=value` overrides one config key (dotted keys for nested values; the value is JSON-parsed when valid, so quote it when it contains brackets). Unknown keys are rejected. `--backend cpu|wasm-simd` selects numerics for the run (rerun uses whatever the record stored). The full ablation study takes about 7 minutes.

---

## 12. Optional: larger corpus

Tiny Shakespeare is enough for the lab UI. For scaling / tokenizer / width studies:

```sh
pnpm corpus fetch          # the 62 books listed in scripts/corpus/gutenberg.json
pnpm corpus build          # → data/raw/gutenberg-corpus.txt, books separated by <|endofbook|>, the 6 validation books last
for v in 2000 4000 8000; do
  pnpm data:prep --input data/raw/gutenberg-corpus.txt --vocab $v \
    --doc-separator '<|endofbook|>' --val-docs 6
done                       # → data/prepared/gutenberg-corpus-{2k,4k,8k}
bash scripts/corpus-runs.sh   # the study's 7 training runs, about 6 hours in total
pnpm exp run corpus-study
```

`--doc-separator` + `--val-docs` holds out whole documents (here, the 6 validation books) instead of a trailing character fraction. `scripts/corpus-runs.sh` trains the runs `corpus-study` expects (`gb-<vocab>-L<layers>-d<d_model>`, 5M tokens each, `--backend wasm`); it skips finished runs and resumes stopped ones, so you can interrupt and restart it. Its flags are a good template for your own runs on these datasets. Compare finished runs in **Run Comparison** (prefer bits per byte). See `experiments/corpus-study/` for the published write-up.

---

## 13. Suggested learning path

1. **Install → data:fetch → data:prep → short `pnpm train`** so `checkpoints/` and `runs/` exist.
2. **`pnpm lab`** → Training Dashboard while a longer run finishes; Generate from an early vs late checkpoint.
3. **Model Explorer** on the best val checkpoint: attention patterns and MLP activations on a familiar line.
4. **Attention Explorer** → pick a head that looks like “previous token” → **Ablate** and see whether generation cares.
5. **`pnpm neuron-sweep`** → Neuron Explorer → live probe → ablate a selective neuron.
6. **Experiment Lab** save → `pnpm exp rerun` so you trust the record pipeline.
7. Second training run with different `--lr` or `--d-model` → **Run Comparison**.

---

## 14. Practical tips

- **Validation loss** in this project is **nats per token** (natural log). Lower is better. Cross-tokenizer comparisons should use bits per byte (Run Comparison does this when needed).
- Checkpoints include `tokenizer.json`; generation and the lab always use the tokenizer the model was trained with.
- Context length is small (`nCtx = 128` by default). Long pasted text in Attention / Model explorers will error with a clear limit message — shorten the prompt.
- Prefer AC power for long trains; laptop power-saving modes change step time a lot.
- `pnpm test:fast` skips slow learning tests when you only changed UI or docs.
- The frame-gap readout and worker architecture matter: if the UI freezes during generate/record, something is wrongly on the main thread — that is a bug, not expected behaviour.

When you are done exploring, the durable artefacts are under `runs/`, `checkpoints/`, and `experiments/` — the same folders the lab was reading all along.
