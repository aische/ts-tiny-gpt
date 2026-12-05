# TinyGPT Research Lab

A small GPT-style language model (~1.8M parameters) built from first principles in TypeScript. The tokenizer, tensors, autograd, Transformer, training loop and interpretability tools are all written from scratch, with no ML framework in the core.

The aim is understanding: build the smallest useful language model whose internal workings can be inspected and experimentally manipulated.

**Build it. Train it. Open it up. Understand what it learned.**

## Status

All phases of the roadmap (0–9) are done: foundations, a BPE tokenizer, a from-scratch numerical engine (tensors, kernels, autograd, AdamW), the Transformer components with named parameters and interpretability hooks, the full GPT model (checked against PyTorch), training (dataset preparation, batching, the training loop with metrics, checkpoints with exact resume, a multi-threaded matmul backend), text generation (temperature, top-k, top-p, checkpoint comparison), and a browser research lab (`pnpm lab`): Model, Attention and Neuron Explorers, Text Generation, a live Training Dashboard and a Run Comparison (curves of up to eight runs on steps, tokens, time or FLOPs, in bits per byte when their vocabularies differ). The first Tiny Shakespeare model reaches a validation loss of 4.50 nats/token (bigram baseline 5.07) in 82 minutes on a laptop; see [`experiments/tinyshakespeare-baseline/`](experiments/tinyshakespeare-baseline/). Phase 8 added interpretability experiments: similarity, ablation and steering as reproducible records (`pnpm exp`), tested to change exactly what they target, and an Experiment Lab in the browser that runs them interactively and saves records that `pnpm exp rerun` checks in Node. Phase 9 added a sparse autoencoder on layer 3's MLP (`pnpm exp run sae`): 2,048 features keep 94% of the next-token loss at about 45 active per token, and the Neuron Explorer browses them beside the neurons. A WebAssembly SIMD matmul backend runs 22× faster than the plain kernels (2.7× all cores), and powers the browser lab. On a 62-book Project Gutenberg corpus, seven runs of 5M tokens compare tokenizers and model sizes in bits per byte: an 8k vocabulary beats 2k by 0.09 bits per byte, and widening the model helps more than adding layers; see [`experiments/corpus-study/`](experiments/corpus-study/).

## Requirements

- Node.js ≥ 24
- pnpm (version pinned in `package.json` → `packageManager`)

## Getting started

```sh
pnpm install
pnpm check      # typecheck + lint + tests
```

## Commands

| Command                                                      | What it does                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pnpm test`                                                  | Run the test suite once, including the learning runs (~12 s)                                                                                                                                                                                                                                                                             |
| `pnpm test:fast`                                             | Run the tests without the slow learning runs (~2 s)                                                                                                                                                                                                                                                                                      |
| `pnpm test:watch`                                            | Run tests in watch mode (skips the slow learning runs)                                                                                                                                                                                                                                                                                   |
| `pnpm typecheck`                                             | Type-check everything with `tsc`                                                                                                                                                                                                                                                                                                         |
| `pnpm lint`                                                  | Lint and check formatting with Biome                                                                                                                                                                                                                                                                                                     |
| `pnpm format`                                                | Format all files with Biome                                                                                                                                                                                                                                                                                                              |
| `pnpm check`                                                 | Typecheck, lint and test                                                                                                                                                                                                                                                                                                                 |
| `pnpm data:fetch`                                            | Download Tiny Shakespeare to `data/raw/`                                                                                                                                                                                                                                                                                                 |
| `pnpm data:prep --input <file> --vocab <n>`                  | Clean, split, tokenize and save a training dataset to `data/prepared/` (`--doc-separator <s> --val-docs N`: hold out the last N documents)                                                                                                                                                                                               |
| `pnpm corpus fetch` · `pnpm corpus build`                    | Download the Project Gutenberg books of `scripts/corpus/gutenberg.json` (checked by title and SHA-256) · strip their licence headers and join them into `data/raw/gutenberg-corpus.txt`                                                                                                                                                  |
| `pnpm train --data <dir> --run <name>`                       | Train a model on all CPU cores (`--backend wasm`: WebAssembly SIMD, faster, rounds slightly differently; `--layers N --d-model D` change the model size); writes `runs/<name>/` and `checkpoints/<name>/`                                                                                                                                |
| `pnpm train --resume checkpoints/<run>`                      | Continue a stopped run from its latest checkpoint (Ctrl-C saves one)                                                                                                                                                                                                                                                                     |
| `pnpm generate --ckpt checkpoints/<run> --prompt "ROMEO:\n"` | Generate text; `--steps 250,3000` compares checkpoints, `--show-probs`, `--interactive`                                                                                                                                                                                                                                                  |
| `pnpm lab`                                                   | Open the research lab in the browser (model in a Web Worker; reads `checkpoints/`, `runs/`, `experiments/`; saves Experiment Lab records)                                                                                                                                                                                                |
| `pnpm tok train --input <file> --vocab <n>`                  | Train a BPE tokenizer (saved to `data/tokenizers/`)                                                                                                                                                                                                                                                                                      |
| `pnpm tok encode --tok <json> <text>`                        | Show how text is split into tokens                                                                                                                                                                                                                                                                                                       |
| `pnpm tok decode --tok <json> <ids>`                         | Turn token ids back into text                                                                                                                                                                                                                                                                                                            |
| `pnpm tok inspect --tok <json> [--file <f>]`                 | Summarize a tokenizer, optionally its use on a file                                                                                                                                                                                                                                                                                      |
| `pnpm exp list`                                              | List the experiments and the recorded runs in `experiments/`                                                                                                                                                                                                                                                                             |
| `pnpm exp run <name> [--ckpt <dir>] [--set key=value]`       | Run an experiment and write a record: tokenizer-comparison, training-report, neuron-sweep, similarity, ablation, steering, the Experiment Lab's lab-ablation, lab-steering, lab-similarity, sae and corpus-study (shortcuts: `pnpm exp:tokenizers`, `exp:shakespeare`, `neuron-sweep`, `exp:similarity`, `exp:ablation`, `exp:steering`) |
| `pnpm exp rerun <record dir>`                                | Run a recorded experiment again from its manifest, verify its inputs by hash, and compare the results                                                                                                                                                                                                                                    |
| `pnpm bench kernels [--backends cpu,workers,wasm]`           | Measure matmul speed (GFLOP/s) on training-step shapes, per backend                                                                                                                                                                                                                                                                      |
| `pnpm bench model [--backends cpu,workers,wasm]`             | Time full training steps of the spec model                                                                                                                                                                                                                                                                                               |
| `pnpm bench accuracy` · `pnpm bench:tfjs`                    | How far the WebAssembly backend deviates from the CPU kernels · TensorFlow.js as a reference                                                                                                                                                                                                                                             |
| `pnpm build:wasm`                                            | Recompile the WebAssembly SIMD kernels (`wasm/matmul.ts`, AssemblyScript)                                                                                                                                                                                                                                                                |
| `pnpm demo:xor`                                              | A small MLP learns XOR (Phase 2 milestone)                                                                                                                                                                                                                                                                                               |
| `pnpm demo:bigram`                                           | A neural bigram language model on Tiny Shakespeare                                                                                                                                                                                                                                                                                       |
| `pnpm parity:export`                                         | Export a model for the PyTorch parity check (see `tools/README.md`)                                                                                                                                                                                                                                                                      |

More commands (interpretability) arrive with later phases.

## Roadmap

| Phase | Theme                                                                  |
| ----- | ---------------------------------------------------------------------- |
| 0     | Foundations: scaffold, utilities, data download                        |
| 1     | Byte-level BPE tokenizer                                               |
| 2     | Numerical engine: tensors, kernels, autograd, AdamW                    |
| 3     | Transformer components: embeddings, attention, MLP, LayerNorm          |
| 4     | GPT model: full forward pass, safetensors weights, benchmarks          |
| 5     | Training: datasets, batching, trainer, checkpoints                     |
| 6     | Inference: sampling and text generation                                |
| 7     | Activation explorer: browser UI for activations, attention and neurons |
| 8     | Interpretability experiments: similarity, ablation, steering           |
| 9     | Advanced research: sparse autoencoders, faster backends, scaling       |

## Layout

```
src/           model core (runs in Node and the browser)
  node/        Node-only adapters (file system, worker threads)
scripts/       command-line entry points, run with tsx
tests/         Vitest tests, mirroring src/
tools/         optional Python checks against PyTorch and safetensors
experiments/   recorded experiment results (small JSON files)
data/          datasets (gitignored)
checkpoints/   model checkpoints (gitignored)
runs/          training metrics (gitignored)
```

Everything in `src/` except `src/node/` must stay browser-compatible: no `node:*` imports. The linter enforces this.

### Trained weights

`checkpoints/`, `runs/` and the large experiment outputs (`*.safetensors` under `experiments/`) are not in git. They are kept as assets of a GitHub release instead. To restore them, run this from the repo root:

```sh
gh release download weights-2026-12-05
shasum -a 256 -c SHA256SUMS
tar -xzf checkpoints.tar.gz            # all checkpoints/, optimizer state included
tar -xzf experiments-and-runs.tar.gz   # runs/ and the SAE / neuron-sweep stores
```

`data/` is not in the release because `pnpm corpus fetch|build` and `pnpm data:prep` rebuild it.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
- Sennrich et al., [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (2016)
- Andrej Karpathy, [Let's build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) and [nanoGPT](https://github.com/karpathy/nanoGPT)
- Anthropic, [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html) (2023)
