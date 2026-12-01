/**
 * Experiment (issue 802, spec §9.5): which heads and neurons matter, judged
 * by switching them off?
 *
 *   pnpm exp:ablation [--ckpt checkpoints/shakespeare-baseline/step-002250] [--layers 0,3]
 *
 * Writes experiments/ablation/<run-id>/ {manifest.json, results.json, report.md}:
 *   - every head, zero- and mean-ablated: increase of validation loss
 *   - every neuron of the chosen layers, mean-ablated: increase of validation loss
 *   - a case study: the "Shrew speaker" neuron L3N264 (found in 705) against random
 *     neurons of the same layer, on predicting ":" after a speaker name
 *   - generations with and without the most important components (same seed)
 */
import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import {
  ablateHeads,
  ablateNeurons,
  compareNextToken,
  generationDiff,
  type HookSpec,
  lossDiff,
  rankAblations,
  siteMeans,
} from '../src/interp/ablation';
import { modelFromCheckpoint } from '../src/io/checkpoint';
import { loadCheckpoint } from '../src/node/fs-checkpoint';
import { loadDataset, sha256 } from '../src/node/fs-dataset';
import { writeFileAtomic } from '../src/node/fs-io';
import { createWorkerBackend } from '../src/node/matmul-workers';
import { setBackend } from '../src/tensor/backend';
import { Rng } from '../src/util/rng';

const ROOT = join(import.meta.dirname, '..');
const { values } = parseArgs({
  options: {
    ckpt: { type: 'string', default: 'checkpoints/shakespeare-baseline/step-002250' },
    layers: { type: 'string', default: '0,3' },
  },
});
const ckpt = await loadCheckpoint(resolve(values.ckpt), { optimizer: false });
const model = modelFromCheckpoint(ckpt);
const dataDir = join(ROOT, ckpt.meta.data?.dir ?? '');
const dataset = await loadDataset(dataDir);
const { tokenizer } = dataset;
const backend = await createWorkerBackend();
setBackend(backend);
const { nLayer, nHead, dFF } = model.config;
const val = dataset.val;
const t0 = performance.now();
const log = (s: string) => console.log(`[${((performance.now() - t0) / 1000).toFixed(0)} s] ${s}`);

// Mean activations (for mean ablation) from a different part of the validation split than the loss.
const meanTokens = val.subarray(val.length / 2);
const lossTokens = val.subarray(0, val.length / 2);
const LOSS = { batchSize: 8, maxBatches: 2 }; // 2,048 tokens
const NEURON_LOSS = { batchSize: 8, maxBatches: 1 }; // 1,024 tokens per neuron
log('mean activations…');
const neuronMeans = Array.from({ length: nLayer }, (_, l) =>
  siteMeans(model, meanTokens, `blocks.${l}.mlp.hook_post`),
);
const headMeans = Array.from({ length: nLayer }, (_, l) =>
  siteMeans(model, meanTokens, `blocks.${l}.attn.hook_z`),
);
const base = lossDiff(model, lossTokens, [], LOSS).base;

// --- Heads ---
log('heads…');
const heads = Array.from({ length: nLayer }, (_, l) =>
  Array.from({ length: nHead }, (_, h) => ({
    layer: l,
    head: h,
    zero: lossDiff(model, lossTokens, [ablateHeads(l, [h])], LOSS).diff,
    mean: lossDiff(
      model,
      lossTokens,
      [ablateHeads(l, [h], 'mean', { means: headMeans[l] as Float64Array })],
      LOSS,
    ).diff,
  })),
).flat();
const allHeads = Array.from({ length: nLayer }, (_, l) => ({
  layer: l,
  mean: lossDiff(
    model,
    lossTokens,
    [ablateHeads(l, [...Array(nHead).keys()], 'mean', { means: headMeans[l] as Float64Array })],
    LOSS,
  ).diff,
}));

// --- Neurons ---
const layers = values.layers.split(',').map(Number);
const neurons: Record<number, { label: string; lossIncrease: number }[]> = {};
for (const l of layers) {
  log(`neurons of layer ${l}…`);
  neurons[l] = rankAblations(
    model,
    lossTokens,
    Array.from({ length: dFF }, (_, n) => ({
      label: `L${l}N${n}`,
      hooks: [ablateNeurons(l, [n], 'mean', { means: neuronMeans[l] as Float64Array })],
    })),
    NEURON_LOSS,
  );
}

// --- Case study: L3N264 and ":" after Shrew speaker names ---
log('case study…');
const shrewNames = ['TRANIO', 'GREMIO', 'LUCENTIO', 'HORTENSIO', 'BAPTISTA', 'BIONDELLO'];
const lead = 'I pray you, sir, what is the matter?\n\n';
const colon = (hooks: HookSpec[]) =>
  shrewNames.map(
    (name) =>
      compareNextToken(model, tokenizer, `${lead}${name}`, hooks, { targets: [':'] }).targets[0]
        ?.ablated as number,
  );
const colonBase = colon([]);
const colon264 = colon([
  ablateNeurons(3, [264], 'mean', { means: neuronMeans[3] as Float64Array }),
]);
const rng = new Rng('random-neurons');
const randomNeurons = Array.from({ length: 20 }, () => rng.int(dFF)).filter((n) => n !== 264);
const colonRandom = randomNeurons.map((n) => {
  const p = colon([ablateNeurons(3, [n], 'mean', { means: neuronMeans[3] as Float64Array })]);
  return {
    neuron: n,
    meanDrop: colonBase.reduce((s, b, i) => s + b - (p[i] as number), 0) / p.length,
  };
});
const drop264 =
  colonBase.reduce((s, b, i) => s + b - (colon264[i] as number), 0) / colonBase.length;
const loss264 = lossDiff(
  model,
  lossTokens,
  [ablateNeurons(3, [264], 'mean', { means: neuronMeans[3] as Float64Array })],
  LOSS,
).diff;

// --- Generation with and without the most important components ---
log('generations…');
const topHead = [...heads].sort((a, b) => b.mean - a.mean)[0] as { layer: number; head: number };
// The most important neuron of the first swept layer (L3N264 is covered separately).
const topNeuron = neurons[layers[0] as number]?.[0]?.label ?? `L${layers[0]}N0`;
const [topL, topN] = topNeuron.slice(1).split('N').map(Number) as [number, number];
const genOptions = { maxNewTokens: 80, temperature: 0.8, topK: 40, seed: 7 };
const prompt = 'TRANIO:\n';
const generations = [
  {
    what: `head L${topHead.layer}H${topHead.head} (mean)`,
    hooks: [
      ablateHeads(topHead.layer, [topHead.head], 'mean', {
        means: headMeans[topHead.layer] as Float64Array,
      }),
    ],
  },
  {
    what: `all heads of layer 0 (mean)`,
    hooks: [
      ablateHeads(0, [...Array(nHead).keys()], 'mean', { means: headMeans[0] as Float64Array }),
    ],
  },
  {
    what: `neuron ${topNeuron} (mean)`,
    hooks: [ablateNeurons(topL, [topN], 'mean', { means: neuronMeans[topL] as Float64Array })],
  },
  {
    what: 'neuron L3N264 (mean)',
    hooks: [ablateNeurons(3, [264], 'mean', { means: neuronMeans[3] as Float64Array })],
  },
].map((g) => ({ what: g.what, ...generationDiff(model, tokenizer, prompt, g.hooks, genOptions) }));
await backend.close();
const seconds = (performance.now() - t0) / 1000;

// --- Record ---
const runId = new Date().toISOString().replace(/:/g, '-').replace(/\..*$/, '');
const outDir = join(ROOT, 'experiments', 'ablation', runId);
const git = (...args: string[]) => {
  try {
    return execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
};
const manifest = {
  experiment: 'ablation',
  runId,
  createdAt: new Date().toISOString(),
  git: {
    sha: git('rev-parse', 'HEAD'),
    dirty: (git('status', '--porcelain', '--untracked-files=no') ?? '') !== '',
  },
  command: `pnpm exp:ablation ${process.argv.slice(2).join(' ')}`.trim(),
  checkpoint: relative(ROOT, ckpt.dir),
  modelSha256: sha256(await readFile(join(ckpt.dir, 'model.safetensors'))),
  data: { dir: relative(ROOT, dataDir), manifestHash: dataset.manifestHash },
  config: {
    lossTokens:
      'first half of the validation split, first 2 batches of 8 × 128 tokens (1 batch for the per-neuron sweep)',
    meanTokens: 'second half of the validation split, 4 batches of 8 × 128',
    layers,
    caseStudy: { neuron: 'L3N264', names: shrewNames, lead, randomNeurons },
    generation: { prompt, ...genOptions },
  },
};
const results = {
  seconds: Number(seconds.toFixed(1)),
  baseLoss: base,
  heads,
  allHeads,
  neurons: Object.fromEntries(
    Object.entries(neurons).map(([l, r]) => [
      l,
      { top: r.slice(0, 15), bottom: r.slice(-5), all: r },
    ]),
  ),
  caseStudy: { colonBase, colon264, drop264, randomDrops: colonRandom, loss264 },
  generations,
};
const fmt = (v: number, d = 4) => (v >= 0 ? '+' : '') + v.toFixed(d);
const table = (head: string[], rows: string[][]) =>
  [
    `| ${head.join(' | ')} |`,
    `|${head.map(() => '---').join('|')}|`,
    ...rows.map((r) => `| ${r.join(' | ')} |`),
  ].join('\n');
const quantiles = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  const q = (f: number) => s[Math.min(s.length - 1, Math.floor(f * s.length))] as number;
  return { min: s[0] as number, p50: q(0.5), p90: q(0.9), p99: q(0.99), max: s.at(-1) as number };
};
const report = `# Ablation: which components matter? (issue 802)

Checkpoint \`${manifest.checkpoint}\`, record \`${runId}\`. Generated by \`${manifest.command}\` (${results.seconds} s).

**Method.**
- **Loss:** mean next-token loss on 2,048 validation tokens (1,024 for the per-neuron sweep). The baseline loss is **${base.toFixed(4)}**.
- **Mean ablation:** replaces a component with its mean activation measured on a *different* part of the validation split. Zero ablation sets it to 0.
- **Heads** are ablated at \`hook_z\`, before the output projection.
- **Reading the numbers:** a positive loss increase means the model got worse without the component.

## Heads

${table(
  ['head', 'zero ablation', 'mean ablation'],
  heads.map((h) => [`L${h.layer}H${h.head}`, fmt(h.zero), fmt(h.mean)]),
)}

All heads of a layer at once (mean): ${allHeads.map((a) => `layer ${a.layer} ${fmt(a.mean)}`).join(' · ')}.

## Neurons (mean ablation, one at a time)

${layers
  .map((l) => {
    const r = neurons[l] as { label: string; lossIncrease: number }[];
    const qs = quantiles(r.map((x) => x.lossIncrease));
    return `### Layer ${l}

Loss increase over its ${dFF} neurons: min ${fmt(qs.min)}, median ${fmt(qs.p50)}, 90% ${fmt(qs.p90)}, 99% ${fmt(qs.p99)}, max ${fmt(qs.max)}.

Largest effects: ${r
      .slice(0, 10)
      .map((x) => `${x.label} ${fmt(x.lossIncrease)}`)
      .join(', ')}.

Ablation *helps* most: ${r
      .slice(-5)
      .reverse()
      .map((x) => `${x.label} ${fmt(x.lossIncrease)}`)
      .join(', ')}.`;
  })
  .join('\n\n')}

## Case study: the "Shrew speaker" neuron L3N264

The neuron sweep (705) found that L3N264 fires on speaker names from *The Taming of the Shrew*. Speaker names are always followed by ":". Does the neuron *cause* that prediction?

Prompt "${JSON.stringify(lead).slice(1, -1)}<NAME>"; probability of ":" next:

${table(
  ['name', 'intact', 'L3N264 mean-ablated'],
  shrewNames.map((n, i) => [
    n,
    (colonBase[i] as number).toFixed(4),
    (colon264[i] as number).toFixed(4),
  ]),
)}

- **Mean drop for L3N264:** ${fmt(drop264)}.
- **Mean drop for 20 random layer-3 neurons:** median ${fmt(quantiles(colonRandom.map((r) => r.meanDrop)).p50)}, max ${fmt(Math.max(...colonRandom.map((r) => r.meanDrop)))}.
- **Validation loss** increase from ablating L3N264: ${fmt(loss264)}.

## Generation with and without ablation

Prompt "${JSON.stringify(prompt).slice(1, -1)}", ${genOptions.maxNewTokens} tokens, temperature ${genOptions.temperature}, top-k ${genOptions.topK}, seed ${genOptions.seed}.

${generations
  .map(
    (
      g,
    ) => `**${g.what}:** ${g.identical ? 'identical' : `same for the first ${g.sameTokens} of ${g.total} tokens`}.

\`\`\`text
intact:  ${JSON.stringify(g.base).slice(1, -1)}
ablated: ${JSON.stringify(g.ablated).slice(1, -1)}
\`\`\``,
  )
  .join('\n\n')}

## Observations

(Written after reading the tables; see the issue.)
`;
const json = (v: unknown) => `${JSON.stringify(v, null, 2)}\n`;
await writeFileAtomic(join(outDir, 'manifest.json'), json(manifest));
await writeFileAtomic(join(outDir, 'results.json'), json(results));
await writeFileAtomic(join(outDir, 'report.md'), report);
log(`done → ${relative(ROOT, outDir)}/`);
