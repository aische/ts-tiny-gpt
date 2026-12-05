# TinyGPT Research Lab

A small GPT-style language model (~1.8M parameters) built from first principles in TypeScript. The tokenizer, tensors, autograd, Transformer, training loop and interpretability tools are all written from scratch, with no ML framework in the core.

The aim is understanding: build the smallest useful language model whose internal workings can be inspected and experimentally manipulated.

**Build it. Train it. Open it up. Understand what it learned.**

## What's inside

- **From scratch:** a byte-level BPE tokenizer, tensors and kernels, autograd, AdamW, the Transformer and a training loop with checkpoints you can resume exactly. The model is checked against PyTorch.
- **Fast enough for a laptop:** a multi-threaded matmul backend and a WebAssembly SIMD backend (22× faster than the plain kernels).
- **Results:** a Tiny Shakespeare model reaches 4.50 nats/token (bigram baseline: 5.07) in 82 minutes on a laptop ([`experiments/tinyshakespeare-baseline/`](experiments/tinyshakespeare-baseline/)). A study of tokenizers and model sizes on 62 Project Gutenberg books finds that an 8k vocabulary beats a 2k one by 0.09 bits per byte and that a wider model helps more than a deeper one ([`experiments/corpus-study/`](experiments/corpus-study/)).
- **Interpretability:** ablation, steering, similarity and a sparse autoencoder with 2,048 features on layer 3's MLP. Experiments are saved as records that you can run again and check.

New to the project? Start with the [tutorial](TUTORIAL.md).

## The research lab

`pnpm lab` opens a browser workbench that runs your trained model in a Web Worker. With it you can:

- **Look inside the model.** The Model Explorer shows every layer and named parameter.
- **Watch attention at work.** The Attention Explorer shows which earlier tokens each head looks at, so you can find heads that track previous tokens, punctuation or rhymes.
- **Find out what neurons do.** The Neuron Explorer finds the text that makes a neuron fire. It also lets you browse the sparse-autoencoder features, which are often easier to read than single neurons.
- **Generate text.** Tune temperature, top-k and top-p, and compare checkpoints to see the model improve from gibberish to something close to Shakespeare.
- **Watch training live.** The Training Dashboard plots loss and other metrics while a run is in progress.
- **Compare runs.** Run Comparison overlays up to eight runs against steps, tokens, time or FLOPs. It switches to bits per byte when the runs use different vocabularies.
- **Change the model and see what happens.** The Experiment Lab runs ablation (turn off a head or neuron), steering (push the model in a chosen direction) and similarity interactively.
- **Save experiments that can be checked.** Each Experiment Lab run saves a record, and `pnpm exp rerun` repeats it in Node, checks the inputs by hash and compares the results.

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
| `pnpm demo:xor`                                              | A small MLP learns XOR                                                                                                                                                                                                                                                                                                                   |
| `pnpm demo:bigram`                                           | A neural bigram language model on Tiny Shakespeare                                                                                                                                                                                                                                                                                       |
| `pnpm parity:export`                                         | Export a model for the PyTorch parity check (see `tools/README.md`)                                                                                                                                                                                                                                                                      |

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
