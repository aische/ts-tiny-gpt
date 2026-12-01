/**
 * Neuron sweep (issue 705): stream a dataset split through a checkpoint and
 * record what makes every MLP neuron fire.
 *
 *   pnpm neuron-sweep --ckpt checkpoints/shakespeare-baseline/step-002250
 *
 * Options: --data <prepared dir> (default: the checkpoint's dataset) --split val|train
 * --layers 0,1,2,3 --top-k 20 --seq 128 --min-context 32 --batch 8 --backend workers|cpu
 *
 * Writes experiments/neuron-sweep/<run-id>/:
 *   manifest.json        checkpoint, dataset, options, git
 *   summary.json         timing, memory, per-layer statistics, highlighted neurons with contexts
 *   neurons.safetensors  + neurons.json: every neuron's statistics, histogram, top examples
 *                        and token rankings (read by the Neuron Explorer, 706)
 */
import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { encodeSweep } from '../src/interp/neuron-store';
import { context, neuronIndex, rankTokens, sweep } from '../src/interp/neurons';
import { modelFromCheckpoint } from '../src/io/checkpoint';
import { loadCheckpoint } from '../src/node/fs-checkpoint';
import { loadDataset, sha256 } from '../src/node/fs-dataset';
import { writeFileAtomic } from '../src/node/fs-io';
import { createWorkerBackend } from '../src/node/matmul-workers';
import { setBackend } from '../src/tensor/backend';

const ROOT = join(import.meta.dirname, '..');
const { values } = parseArgs({
  options: {
    ckpt: { type: 'string' },
    data: { type: 'string' },
    split: { type: 'string', default: 'val' },
    layers: { type: 'string' },
    'top-k': { type: 'string', default: '20' },
    seq: { type: 'string' },
    'min-context': { type: 'string', default: '32' },
    batch: { type: 'string', default: '8' },
    backend: { type: 'string', default: 'workers' },
  },
});
if (!values.ckpt) {
  console.error(
    'Usage: pnpm neuron-sweep --ckpt <checkpoint dir> [--data <prepared dir>] [--split val|train]',
  );
  process.exit(1);
}
if (values.split !== 'val' && values.split !== 'train') {
  console.error('--split must be val or train');
  process.exit(1);
}

const ckpt = await loadCheckpoint(resolve(values.ckpt), { optimizer: false });
const model = modelFromCheckpoint(ckpt);
const dataDir = resolve(values.data ?? join(ROOT, ckpt.meta.data?.dir ?? ''));
const dataset = await loadDataset(dataDir);
if (dataset.tokenizer.vocabSize !== model.config.vocabSize) {
  console.error(
    `${dataDir}: vocabulary ${dataset.tokenizer.vocabSize} doesn't match the model's ${model.config.vocabSize}`,
  );
  process.exit(1);
}
const tokens = values.split === 'val' ? dataset.val : dataset.train;
const layers = values.layers
  ? values.layers.split(',').map(Number)
  : Array.from({ length: model.config.nLayer }, (_, l) => l);
const options = {
  layers,
  seqLen: values.seq ? Number(values.seq) : model.config.nCtx,
  minContext: Number(values['min-context']),
  batchSize: Number(values.batch),
  topK: Number(values['top-k']),
};
const backend = values.backend === 'workers' ? await createWorkerBackend() : undefined;
if (backend) setBackend(backend);

const fmt = (n: number) => n.toLocaleString('en');
console.log(
  `Sweeping ${relative(ROOT, ckpt.dir)} over ${fmt(tokens.length)} ${values.split} tokens: ` +
    `${layers.length} layers × ${model.config.dFF} neurons, top ${options.topK}, windows of ${options.seqLen} with ${options.minContext} tokens of context`,
);
const rssBefore = process.memoryUsage().rss;
let peakRss = rssBefore;
const t0 = performance.now();
const result = sweep(model, tokens, {
  ...options,
  onProgress: (done, total) => {
    peakRss = Math.max(peakRss, process.memoryUsage().rss);
    process.stdout.write(
      `\r  ${fmt(done)} / ${fmt(total)} tokens (${((100 * done) / total).toFixed(0)}%)`,
    );
  },
});
const sweepMs = performance.now() - t0;
process.stdout.write('\n');
await backend?.close();

// --- Summary: per layer, and a few highlighted neurons with their contexts ---
const { tokenizer } = dataset;
const show = (ids: number[]) => tokenizer.decode(ids);
const describe = (layer: number, n: number) => {
  const i = neuronIndex(result, layer, n);
  const top = Array.from({ length: Math.min(5, result.topK) }, (_, j) => {
    const position = result.topPositions[i * result.topK + j] as number;
    const c = context(tokens, position, 12, 3);
    return {
      value: Number((result.topValues[i * result.topK + j] as number).toFixed(3)),
      position,
      before: show(c.ids.slice(0, c.at)),
      token: show([c.ids[c.at] as number]),
      after: show(c.ids.slice(c.at + 1)),
    };
  });
  const ranks = rankTokens(result, layer, n, { k: 8 });
  return {
    layer,
    neuron: n,
    max: Number((result.max[i] as number).toFixed(3)),
    mean: Number((result.mean[i] as number).toFixed(4)),
    fracPositive: Number((result.fracPositive[i] as number).toFixed(3)),
    topContexts: top,
    topTokens: ranks.top.map((r) => ({
      token: show([r.token]),
      mean: Number(r.mean.toFixed(3)),
      count: r.count,
    })),
  };
};
const perLayer = layers.map((layer) => {
  const idx = Array.from({ length: model.config.dFF }, (_, n) => neuronIndex(result, layer, n));
  const maxes = idx.map((i) => result.max[i] as number);
  const fracs = idx.map((i) => result.fracPositive[i] as number);
  const byMax = [...maxes.keys()].sort((a, b) => (maxes[b] as number) - (maxes[a] as number));
  return {
    layer,
    meanFracPositive: Number((fracs.reduce((a, b) => a + b, 0) / fracs.length).toFixed(3)),
    /** Neurons whose activation never exceeded 0.01 on any token. */
    nearlyDead: maxes.filter((m) => m <= 0.01).length,
    /** Neurons positive on fewer than 1% of tokens (sparse "feature detectors"). */
    sparse: fracs.filter((f) => f < 0.01).length,
    maxActivation: Number((maxes[byMax[0] as number] as number).toFixed(3)),
    highlights: byMax.slice(0, 3).map((n) => describe(layer, n)),
  };
});

const runId = new Date().toISOString().replace(/:/g, '-').replace(/\..*$/, '');
const outDir = join(ROOT, 'experiments', 'neuron-sweep', runId);
const git = (...args: string[]) => {
  try {
    return execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
};
const source = {
  checkpoint: relative(ROOT, ckpt.dir),
  modelSha256: sha256(await readFile(join(ckpt.dir, 'model.safetensors'))),
  data: { dir: relative(ROOT, dataDir), manifestHash: dataset.manifestHash, split: values.split },
  options,
};
const files = encodeSweep(result, { source });
const manifest = {
  experiment: 'neuron-sweep',
  runId,
  createdAt: new Date().toISOString(),
  git: {
    sha: git('rev-parse', 'HEAD'),
    dirty: (git('status', '--porcelain', '--untracked-files=no') ?? '') !== '',
  },
  command: `pnpm neuron-sweep ${process.argv.slice(2).join(' ')}`,
  ...source,
  backend: backend?.name ?? 'cpu',
};
const summary = {
  tokens: result.tokens,
  neurons: layers.length * model.config.dFF,
  sweepSeconds: Number((sweepMs / 1000).toFixed(1)),
  tokensPerSecond: Math.round(result.tokens / (sweepMs / 1000)),
  peakRssMiB: Math.round(peakRss / 2 ** 20),
  storeBytes: files['neurons.safetensors'].byteLength,
  perLayer,
};
const json = (v: unknown) => `${JSON.stringify(v, null, 2)}\n`;
await writeFileAtomic(join(outDir, 'manifest.json'), json(manifest));
await writeFileAtomic(join(outDir, 'summary.json'), json(summary));
await writeFileAtomic(join(outDir, 'neurons.safetensors'), files['neurons.safetensors']);
await writeFileAtomic(join(outDir, 'neurons.json'), files['neurons.json']);

console.log(
  `Done in ${summary.sweepSeconds} s (${fmt(summary.tokensPerSecond)} tokens/s), peak RSS ${summary.peakRssMiB} MiB, ` +
    `store ${(summary.storeBytes / 2 ** 20).toFixed(1)} MiB → ${relative(ROOT, outDir)}/`,
);
for (const l of perLayer) {
  console.log(
    `\nlayer ${l.layer}: positive on ${(100 * l.meanFracPositive).toFixed(1)}% of tokens on average; ` +
      `${l.sparse} sparse (< 1%), ${l.nearlyDead} nearly dead (max ≤ 0.01); highest activation ${l.maxActivation}`,
  );
  for (const h of l.highlights) {
    console.log(
      `  neuron ${h.neuron} (max ${h.max}, positive on ${(100 * h.fracPositive).toFixed(1)}%):`,
    );
    for (const c of h.topContexts.slice(0, 3)) {
      console.log(
        `    ${c.value.toFixed(2)}  …${JSON.stringify(c.before).slice(1, -1)}[${JSON.stringify(c.token).slice(1, -1)}]${JSON.stringify(c.after).slice(1, -1)}…`,
      );
    }
    console.log(
      `    top tokens: ${h.topTokens
        .slice(0, 6)
        .map((t) => `${JSON.stringify(t.token)} ${t.mean}`)
        .join(', ')}`,
    );
  }
}
