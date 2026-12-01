/**
 * Report on a training run (issue 507): baselines (uniform, unigram and
 * bigram count models with add-α smoothing, α picked on the validation split,
 * which flatters the baselines), the loss of every checkpoint on validation
 * and on an equally large training sample, the loss curves, and text sampled
 * from every checkpoint with the same seeds. Losses are also given per
 * character, to compare across tokenizers.
 *
 * Inputs (verified on rerun): runs/<run>/metrics.jsonl and every checkpoint
 * of the run, by hash.
 */
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { noGrad } from '../../autograd/graph';
import { bigramCounts, countModelLoss } from '../../demos/bigram';
import { modelFromCheckpoint } from '../../io/checkpoint';
import type { GPT } from '../../model/gpt';
import type { Tensor } from '../../tensor/tensor';
import { evalBatches } from '../../training/batching';
import type { EvalRecord, TrainStepRecord } from '../../training/metrics';
import { Rng } from '../../util/rng';
import { listCheckpoints, loadCheckpoint } from '../fs-checkpoint';
import { loadDataset, sha256 } from '../fs-dataset';
import { type ExperimentContext, InputError, type Runner } from './framework';

const defaults = {
  run: 'shakespeare-baseline',
  prompts: ['\n', 'JULIET:\n'],
  sampleTokens: 200,
  temperature: 0.8,
  alphas: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10],
};
type Config = typeof defaults;

interface CheckpointInput {
  name: string;
  step: number;
  modelSha256: string;
}

async function run(ctx: ExperimentContext, config: Config) {
  const { root } = ctx;
  const runDir = join(root, 'runs', config.run);
  const ckptDir = join(root, 'checkpoints', config.run);
  if (!existsSync(join(runDir, 'metrics.jsonl'))) {
    throw new InputError(
      `runs/${config.run}/metrics.jsonl not found (runs/ is not in git: it comes from pnpm train --run ${config.run})`,
    );
  }
  const metricsText = await readFile(join(runDir, 'metrics.jsonl'), 'utf8');
  const metricsSha256 = sha256(metricsText);
  const expected = ctx.expectedInputs as
    | { metricsSha256?: string; checkpoints?: CheckpointInput[] }
    | undefined;
  if (expected?.metricsSha256 && expected.metricsSha256 !== metricsSha256) {
    throw new InputError(
      `runs/${config.run}/metrics.jsonl has changed since the record was made (training resumed or rerun?)`,
    );
  }
  for (const c of expected?.checkpoints ?? []) {
    const file = join(ckptDir, c.name, 'model.safetensors');
    if (!existsSync(file)) {
      throw new InputError(
        `checkpoint checkpoints/${config.run}/${c.name} (step ${c.step}) not found; it is not in git and must be recreated by training`,
      );
    }
    const hash = sha256(await readFile(file));
    if (hash !== c.modelSha256) {
      throw new InputError(
        `checkpoint checkpoints/${config.run}/${c.name} has changed since the record: ${hash.slice(0, 12)}… instead of ${c.modelSha256.slice(0, 12)}…`,
      );
    }
  }

  const runConfig = JSON.parse(await readFile(join(runDir, 'config.json'), 'utf8'));
  const records = metricsText
    .split('\n')
    .filter((l) => l.trim() !== '')
    .map((l) => JSON.parse(l) as TrainStepRecord | EvalRecord);
  const trainRecords = records.filter((r): r is TrainStepRecord => r.type === 'train');
  const evalRecords = records.filter((r): r is EvalRecord => r.type === 'eval');
  const dataset = await loadDataset(join(root, runConfig.data.dir));
  if (dataset.manifestHash !== runConfig.data.manifestHash) {
    throw new InputError(
      `${runConfig.data.dir} is not the dataset run ${config.run} was trained on`,
    );
  }
  const V = dataset.tokenizer.vocabSize;
  const { train, val } = dataset;
  const valChars = dataset.manifest.files.val.chars;
  const perChar = (nats: number) => (nats * val.length) / valChars;

  ctx.log('baselines…');
  const unigramLoss = (alpha: number) => {
    const counts = new Float64Array(V);
    for (const id of train) counts[id] = (counts[id] as number) + 1;
    const total = train.length + alpha * V;
    let nll = 0;
    for (const id of val) nll -= Math.log(((counts[id] as number) + alpha) / total);
    return nll / val.length;
  };
  const best = (loss: (alpha: number) => number) =>
    config.alphas
      .map((alpha) => ({ alpha, loss: loss(alpha) }))
      .reduce((a, b) => (b.loss < a.loss ? b : a));
  const pairCounts = bigramCounts(train, V);
  const baselines = {
    uniform: { loss: Math.log(V) },
    unigram: best(unigramLoss),
    bigram: best((alpha) => countModelLoss(pairCounts, val, V, alpha)),
  };

  const meanLoss = (model: GPT, tokens: ArrayLike<number>) => {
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
  };
  /** Sample with temperature; the context is cropped to nCtx. (Kept as in 507 so its records reproduce.) */
  const sample = (model: GPT, prompt: string, rng: Rng) => {
    const ids = dataset.tokenizer.encode(prompt);
    const start = ids.length;
    const probs = new Float64Array(V);
    for (let i = 0; i < config.sampleTokens; i++) {
      const logits = model.predictNext(ids.slice(-model.config.nCtx));
      let max = Number.NEGATIVE_INFINITY;
      for (let v = 0; v < V; v++) max = Math.max(max, (logits[v] as number) / config.temperature);
      for (let v = 0; v < V; v++)
        probs[v] = Math.exp((logits[v] as number) / config.temperature - max);
      ids.push(rng.choiceWeighted(probs));
    }
    return prompt + dataset.tokenizer.decode(ids.slice(start));
  };

  const trainSample = train.subarray(0, val.length);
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
    config.prompts.forEach((prompt, i) => {
      samples.push({ step, prompt, text: sample(model, prompt, new Rng(`sample-${i}`)) });
    });
    ctx.log(`${name}: val ${valLoss.toFixed(4)}, train sample ${trainLoss.toFixed(4)}`);
  }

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
    sampling: {
      prompts: config.prompts,
      tokens: config.sampleTokens,
      temperature: config.temperature,
      seeds: 'sample-<prompt index>',
    },
  };

  const samplesMd = [
    `# Samples from run ${config.run}`,
    '',
    `${config.sampleTokens} tokens per sample, temperature ${config.temperature}, the same seed for a prompt at every checkpoint, so differences come from the weights.`,
    '',
    ...samples.flatMap((s) => [
      `## Step ${s.step}, prompt ${JSON.stringify(s.prompt)}`,
      '',
      '```text',
      s.text.replace(/```/g, "'''"),
      '```',
      '',
    ]),
  ].join('\n');

  const lossChart = () => {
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
    let trainLabelY = y(lastTrain.loss) + 4;
    let valLabelY = y(lastVal.loss) + 4;
    if (Math.abs(trainLabelY - valLabelY) < 14) {
      const mid = (trainLabelY + valLabelY) / 2;
      const valHigher = lastVal.loss >= lastTrain.loss;
      valLabelY = mid + (valHigher ? -7 : 7);
      trainLabelY = mid + (valHigher ? 7 : -7);
    }
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="system-ui, -apple-system, sans-serif" font-size="12" role="img" aria-label="Training and validation loss of run ${config.run}">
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
  };

  return {
    results,
    inputs: {
      run: config.run,
      metricsSha256,
      dataset: { dir: runConfig.data.dir, manifestHash: dataset.manifestHash },
      checkpoints: checkpoints.map((c) => ({
        name: c.name,
        step: c.step,
        modelSha256: c.modelSha256,
      })),
    },
    files: { 'loss.svg': lossChart(), 'samples.md': samplesMd },
  };
}

export const trainingReport: Runner<Config> = {
  name: 'training-report',
  description:
    'Baselines, every checkpoint’s losses, samples and the loss chart of a training run (issue 507)',
  needs: { checkpoint: false, dataset: 'none' },
  defaults,
  volatile: [],
  compareFiles: ['loss.svg', 'samples.md'],
  useWorkers: true,
  run,
  fromLegacy: (legacy) => {
    const command = String(legacy.command ?? '');
    const arg = (name: string) => new RegExp(`--${name} (\\S+)`).exec(command)?.[1];
    const trainingRun = legacy.trainingRun as {
      run: string;
      data: { dir: string; manifestHash: string };
    };
    return {
      config: {
        ...defaults,
        run: arg('run') ?? trainingRun.run,
        sampleTokens: Number(arg('sample-tokens') ?? defaults.sampleTokens),
        temperature: Number(arg('temperature') ?? defaults.temperature),
      },
      inputs: {
        run: trainingRun.run,
        dataset: { dir: trainingRun.data.dir, manifestHash: trainingRun.data.manifestHash },
        checkpoints: legacy.checkpoints,
      },
    };
  },
};
