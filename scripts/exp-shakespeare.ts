/**
 * Experiment record for a Tiny Shakespeare training run (issue 507).
 *
 *   pnpm exp:shakespeare --run <name> [--sample-tokens 200] [--temperature 0.8]
 *
 * Reads runs/<run>/{config.json, metrics.jsonl} and every checkpoint in
 * checkpoints/<run>/, and writes experiments/tinyshakespeare-baseline/<run-id>/:
 *
 *   manifest.json   what was measured: run config, dataset hash, checkpoint hashes, git
 *   results.json    baselines, loss of every checkpoint on validation and on an
 *                   equally large training sample, the loss curves, timing
 *   samples.md      text sampled from every checkpoint (same prompts and seeds)
 *   loss.svg        training and validation loss with the baselines
 *
 * Baselines (same 4k tokens): uniform (ln V), a unigram and a bigram count model
 * with add-α smoothing, α picked on the validation split (which flatters the
 * baselines, not the model). Losses are also given per character, to compare
 * across tokenizers (e.g. the 1k-vocabulary bigram of issue 207).
 */
import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join, relative } from 'node:path';
import { parseArgs } from 'node:util';
import { noGrad } from '../src/autograd/graph';
import { bigramCounts, countModelLoss } from '../src/demos/bigram';
import { modelFromCheckpoint } from '../src/io/checkpoint';
import type { GPT } from '../src/model/gpt';
import { listCheckpoints, loadCheckpoint } from '../src/node/fs-checkpoint';
import { loadDataset, sha256 } from '../src/node/fs-dataset';
import { writeFileAtomic } from '../src/node/fs-io';
import { createWorkerBackend } from '../src/node/matmul-workers';
import { setBackend } from '../src/tensor/backend';
import type { Tensor } from '../src/tensor/tensor';
import { evalBatches } from '../src/training/batching';
import type { EvalRecord, TrainStepRecord } from '../src/training/metrics';
import { Rng } from '../src/util/rng';

const ROOT = join(import.meta.dirname, '..');
const EXPERIMENT = 'tinyshakespeare-baseline';
const PROMPTS = ['\n', 'JULIET:\n'];
const ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10];

const { values } = parseArgs({
  options: {
    run: { type: 'string' },
    'sample-tokens': { type: 'string', default: '200' },
    temperature: { type: 'string', default: '0.8' },
  },
});
if (!values.run) {
  console.error('Usage: pnpm exp:shakespeare --run <name>');
  process.exit(1);
}
const run = values.run;
const sampleTokens = Number(values['sample-tokens']);
const temperature = Number(values.temperature);

const config = JSON.parse(await readFile(join(ROOT, 'runs', run, 'config.json'), 'utf8'));
const records = (await readFile(join(ROOT, 'runs', run, 'metrics.jsonl'), 'utf8'))
  .split('\n')
  .filter((l) => l.trim() !== '')
  .map((l) => JSON.parse(l) as TrainStepRecord | EvalRecord);
const trainRecords = records.filter((r): r is TrainStepRecord => r.type === 'train');
const evalRecords = records.filter((r): r is EvalRecord => r.type === 'eval');

const dataset = await loadDataset(join(ROOT, config.data.dir));
if (dataset.manifestHash !== config.data.manifestHash) {
  throw new Error(`${config.data.dir} is not the dataset run ${run} was trained on`);
}
const V = dataset.tokenizer.vocabSize;
const { train, val } = dataset;
const valChars = dataset.manifest.files.val.chars;
const perChar = (nats: number) => (nats * val.length) / valChars;
const backend = await createWorkerBackend();
setBackend(backend);

// --- Baselines ---
console.log('baselines…');
const unigramLoss = (alpha: number) => {
  const counts = new Float64Array(V);
  for (const id of train) counts[id] = (counts[id] as number) + 1;
  const total = train.length + alpha * V;
  let nll = 0;
  for (const id of val) nll -= Math.log(((counts[id] as number) + alpha) / total);
  return nll / val.length;
};
const best = (loss: (alpha: number) => number) =>
  ALPHAS.map((alpha) => ({ alpha, loss: loss(alpha) })).reduce((a, b) => (b.loss < a.loss ? b : a));
const pairCounts = bigramCounts(train, V);
const baselines = {
  uniform: { loss: Math.log(V) },
  unigram: best(unigramLoss),
  bigram: best((alpha) => countModelLoss(pairCounts, val, V, alpha)),
};

// --- Every checkpoint: validation loss, training-sample loss, samples ---
function meanLoss(model: GPT, tokens: ArrayLike<number>): number {
  let sum = 0;
  let n = 0;
  noGrad(() => {
    for (const batch of evalBatches(tokens, 16, model.config.nCtx)) {
      const { loss } = model.forward(batch.inputs, {
        B: batch.batchSize,
        T: batch.seqLen,
        targets: batch.targets,
      });
      const count = batch.batchSize * batch.seqLen;
      sum += (loss as Tensor).item() * count;
      n += count;
    }
  });
  return sum / n;
}

/** Sample with temperature (601 will provide the real sampler); the context is cropped to nCtx. */
function sample(model: GPT, prompt: string, rng: Rng): string {
  const ids = dataset.tokenizer.encode(prompt);
  const start = ids.length;
  const probs = new Float64Array(V);
  for (let i = 0; i < sampleTokens; i++) {
    const logits = model.predictNext(ids.slice(-model.config.nCtx));
    let max = Number.NEGATIVE_INFINITY;
    for (let v = 0; v < V; v++) max = Math.max(max, (logits[v] as number) / temperature);
    for (let v = 0; v < V; v++) probs[v] = Math.exp((logits[v] as number) / temperature - max);
    ids.push(rng.choiceWeighted(probs));
  }
  return prompt + dataset.tokenizer.decode(ids.slice(start));
}

const trainSample = train.subarray(0, val.length); // as many tokens as the validation split
const ckptDir = join(ROOT, 'checkpoints', run);
const checkpoints = [];
const samples: { step: number; prompt: string; text: string }[] = [];
for (const name of await listCheckpoints(ckptDir)) {
  const ckpt = await loadCheckpoint(join(ckptDir, name), { optimizer: false });
  const model = modelFromCheckpoint(ckpt);
  const step = ckpt.meta.training?.step ?? 0;
  const valLoss = meanLoss(model, val);
  const trainLoss = meanLoss(model, trainSample);
  checkpoints.push({
    name,
    step,
    epochs: (ckpt.meta.training?.tokensSeen ?? 0) / train.length,
    valLoss,
    trainSampleLoss: trainLoss,
    gap: valLoss - trainLoss,
    valNatsPerChar: perChar(valLoss),
    modelSha256: sha256(await readFile(join(ckptDir, name, 'model.safetensors'))),
  });
  PROMPTS.forEach((prompt, i) => {
    samples.push({ step, prompt, text: sample(model, prompt, new Rng(`sample-${i}`)) });
  });
  console.log(`${name}: val ${valLoss.toFixed(4)}, train sample ${trainLoss.toFixed(4)}`);
}
await backend.close();

// --- Curves and timing ---
const BUCKET = 25;
const trainCurve: { step: number; loss: number }[] = [];
for (let i = 0; i < trainRecords.length; i += BUCKET) {
  const chunk = trainRecords.slice(i, i + BUCKET);
  trainCurve.push({
    step: (chunk.at(-1) as TrainStepRecord).step,
    loss: chunk.reduce((s, r) => s + r.trainLoss, 0) / chunk.length,
  });
}
const valCurve = evalRecords.map((r) => ({ step: r.step, loss: r.valLoss }));
const last = trainRecords.at(-1) as TrainStepRecord;
const evalMs = evalRecords.reduce((s, r) => s + r.evalMs, 0);
const bestVal = valCurve.reduce((a, b) => (b.loss < a.loss ? b : a));
const results = {
  units: 'nats per token unless named per char; vocabulary 4,000',
  valTokens: val.length,
  valChars,
  baselines: Object.fromEntries(
    Object.entries(baselines).map(([k, b]) => [k, { ...b, natsPerChar: perChar(b.loss) }]),
  ),
  bestEval: { ...bestVal, natsPerChar: perChar(bestVal.loss) },
  finalEval: valCurve.at(-1),
  checkpoints,
  timing: {
    steps: last.step,
    trainingMs: last.elapsedMs,
    evaluationMs: evalMs,
    meanTokensPerSec: last.tokensSeen / (last.elapsedMs / 1000),
    epochs: last.tokensSeen / train.length,
  },
  curves: { trainMeanPer25Steps: trainCurve, val: valCurve },
  sampling: { prompts: PROMPTS, tokens: sampleTokens, temperature, seeds: 'sample-<prompt index>' },
};

// --- Write the record ---
const runId = new Date().toISOString().replace(/:/g, '-').replace(/\..*$/, '');
const outDir = join(ROOT, 'experiments', EXPERIMENT, runId);
const git = (...args: string[]) => {
  try {
    return execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
};
const manifest = {
  experiment: EXPERIMENT,
  runId,
  createdAt: new Date().toISOString(),
  git: {
    sha: git('rev-parse', 'HEAD'),
    dirty: (git('status', '--porcelain', '--untracked-files=no') ?? '') !== '',
  },
  command: `pnpm exp:shakespeare --run ${run} --sample-tokens ${sampleTokens} --temperature ${temperature}`,
  trainingRun: config,
  checkpoints: checkpoints.map((c) => ({ name: c.name, step: c.step, modelSha256: c.modelSha256 })),
};
const json = (v: unknown) =>
  `${JSON.stringify(v, (_, x) => (x === Number.POSITIVE_INFINITY ? 'Infinity' : x), 2)}\n`;
await writeFileAtomic(join(outDir, 'manifest.json'), json(manifest));
await writeFileAtomic(join(outDir, 'results.json'), json(results));
await writeFileAtomic(join(outDir, 'loss.svg'), lossChart());
await writeFileAtomic(
  join(outDir, 'samples.md'),
  [
    `# Samples from run ${run}`,
    '',
    `${sampleTokens} tokens per sample, temperature ${temperature}, the same seed for a prompt at every checkpoint, so differences come from the weights.`,
    '',
    ...samples.flatMap((s) => [
      `## Step ${s.step}, prompt ${JSON.stringify(s.prompt)}`,
      '',
      '```text',
      s.text.replace(/```/g, "'''"),
      '```',
      '',
    ]),
  ].join('\n'),
);
console.log(`Wrote ${relative(ROOT, outDir)}/`);

/** Training (mean per 25 steps) and validation loss, with the baselines as dashed lines. */
function lossChart(): string {
  const W = 720;
  const H = 400;
  const m = { left: 56, right: 132, top: 24, bottom: 44 };
  const maxStep = last.step;
  const lows = [...trainCurve, ...valCurve].map((p) => p.loss);
  const yMin = Math.floor(Math.min(...lows, baselines.bigram.loss) * 2) / 2;
  const yMax = Math.ceil(Math.log(V) * 2) / 2;
  const x = (s: number) => m.left + (s / maxStep) * (W - m.left - m.right);
  const y = (l: number) => m.top + ((yMax - l) / (yMax - yMin)) * (H - m.top - m.bottom);
  const path = (pts: { step: number; loss: number }[]) =>
    pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.step).toFixed(1)},${y(p.loss).toFixed(1)}`).join('');
  const yTicks: number[] = [];
  for (let t = yMin; t <= yMax + 1e-9; t += 0.5) yTicks.push(t);
  // A "nice" tick spacing (1, 2 or 5 × 10^k) giving about six ticks.
  const raw = maxStep / 6;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const stepTick = ([1, 2, 5, 10].find((f) => f * pow >= raw) as number) * pow;
  const xTicks: number[] = [];
  for (let s = 0; s <= maxStep; s += stepTick) xTicks.push(s);
  const refs = [
    ['uniform', baselines.uniform.loss],
    ['unigram', baselines.unigram.loss],
    ['bigram', baselines.bigram.loss],
  ] as const;
  const lastTrain = trainCurve.at(-1) as { step: number; loss: number };
  const lastVal = valCurve.at(-1) as { step: number; loss: number };
  // End labels: keep them at least 14 px apart, validation above if it is higher.
  let trainLabelY = y(lastTrain.loss) + 4;
  let valLabelY = y(lastVal.loss) + 4;
  if (Math.abs(trainLabelY - valLabelY) < 14) {
    const mid = (trainLabelY + valLabelY) / 2;
    const valHigher = lastVal.loss >= lastTrain.loss;
    valLabelY = mid + (valHigher ? -7 : 7);
    trainLabelY = mid + (valHigher ? 7 : -7);
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="system-ui, -apple-system, sans-serif" font-size="12" role="img" aria-label="Training and validation loss of run ${run}">
<style>
  .bg { fill: #ffffff } .text { fill: #191919 } .muted { fill: #666666 } .grid { stroke: #e6e6e6 }
  .ref { stroke: #9c9c9c } .train { stroke: #257de0 } .val { stroke: #f47230 } .valdot { fill: #f47230; stroke: #ffffff }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #191919 } .text { fill: #efefef } .muted { fill: #9c9c9c } .grid { stroke: #333333 }
    .ref { stroke: #666666 } .train { stroke: #338ced } .val { stroke: #e76624 } .valdot { fill: #e76624; stroke: #191919 }
  }
</style>
<rect class="bg" width="${W}" height="${H}"/>
${yTicks.map((t) => `<line class="grid" x1="${m.left}" x2="${W - m.right}" y1="${y(t)}" y2="${y(t)}"/><text class="muted" x="${m.left - 8}" y="${y(t) + 4}" text-anchor="end">${t.toFixed(1)}</text>`).join('\n')}
${xTicks.map((s) => `<text class="muted" x="${x(s)}" y="${H - m.bottom + 18}" text-anchor="middle">${s}</text>`).join('\n')}
<text class="muted" x="${(m.left + W - m.right) / 2}" y="${H - 6}" text-anchor="middle">optimizer step</text>
<text class="muted" x="14" y="${(m.top + H - m.bottom) / 2}" text-anchor="middle" transform="rotate(-90 14 ${(m.top + H - m.bottom) / 2})">loss (nats per token)</text>
${refs.map(([name, l]) => `<line class="ref" x1="${m.left}" x2="${W - m.right}" y1="${y(l)}" y2="${y(l)}" stroke-width="1.5" stroke-dasharray="4 4"/><text class="muted" x="${W - m.right + 6}" y="${y(l) + 4}">${name} ${l.toFixed(2)}</text>`).join('\n')}
<path class="train" d="${path(trainCurve)}" fill="none" stroke-width="2" stroke-linejoin="round"/>
<path class="val" d="${path(valCurve)}" fill="none" stroke-width="2" stroke-linejoin="round"/>
${valCurve.map((p) => `<circle class="valdot" cx="${x(p.step)}" cy="${y(p.loss)}" r="4" stroke-width="2"><title>step ${p.step}: validation ${p.loss.toFixed(3)}</title></circle>`).join('\n')}
<text class="text" x="${x(lastTrain.step) + 8}" y="${trainLabelY}">train ${lastTrain.loss.toFixed(2)}</text>
<text class="text" x="${x(lastVal.step) + 8}" y="${valLabelY}">validation ${lastVal.loss.toFixed(2)}</text>
<g transform="translate(${m.left + 12},${m.top + 8})">
  <rect class="bg" x="-6" y="-12" width="250" height="22" opacity="0.9"/>
  <line class="train" x1="0" x2="18" y1="0" y2="0" stroke-width="2"/><text class="text" x="24" y="4">training (mean of 25 steps)</text>
  <line class="val" x1="170" x2="188" y1="0" y2="0" stroke-width="2"/><text class="text" x="194" y="4">validation</text>
</g>
</svg>
`;
}
