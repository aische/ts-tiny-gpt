/**
 * Train a GPT on a prepared dataset (issue 503).
 *
 *   pnpm train --data data/prepared/tinyshakespeare-4k --run shakespeare-1
 *
 * Model: --model default|tiny (vocabulary from the dataset's tokenizer), --model-seed.
 * Training (defaults in DEFAULT_TRAIN_CONFIG): --steps --batch --seq --accum --lr
 * --min-lr-ratio --warmup --wd --clip --eval-every --eval-batches (a number or "all")
 * --ckpt-every --layer-stats-every --seed. Other: --print-every 1, --force.
 *
 * Writes runs/<run>/config.json and runs/<run>/metrics.jsonl.
 * Ctrl-C stops after the current step; press it again to quit immediately.
 */
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { DEFAULT_CONFIG, type ModelConfig, TEST_TINY_CONFIG, withVocab } from '../src/model/config';
import { GPT } from '../src/model/gpt';
import { loadDataset } from '../src/node/fs-dataset';
import { writeFileAtomic } from '../src/node/fs-io';
import { JsonlWriter, toJson } from '../src/node/fs-metrics';
import {
  DEFAULT_TRAIN_CONFIG,
  type TrainConfig,
  Trainer,
  TrainingDivergedError,
} from '../src/training/trainer';

const ROOT = join(import.meta.dirname, '..');
const { values } = parseArgs({
  options: {
    data: { type: 'string' },
    run: { type: 'string' },
    model: { type: 'string', default: 'default' },
    'model-seed': { type: 'string', default: 'gpt' },
    steps: { type: 'string' },
    batch: { type: 'string' },
    seq: { type: 'string' },
    accum: { type: 'string' },
    lr: { type: 'string' },
    'min-lr-ratio': { type: 'string' },
    warmup: { type: 'string' },
    wd: { type: 'string' },
    clip: { type: 'string' },
    'eval-every': { type: 'string' },
    'eval-batches': { type: 'string' },
    'ckpt-every': { type: 'string' },
    'layer-stats-every': { type: 'string' },
    seed: { type: 'string' },
    'print-every': { type: 'string', default: '1' },
    force: { type: 'boolean', default: false },
  },
});

if (!values.data || !values.run) {
  console.error('Usage: pnpm train --data <prepared dataset dir> --run <name> [options]');
  process.exit(1);
}
const presets: Record<string, ModelConfig> = { default: DEFAULT_CONFIG, tiny: TEST_TINY_CONFIG };
const preset = presets[values.model];
if (!preset) {
  console.error(`Unknown --model "${values.model}" (use default or tiny)`);
  process.exit(1);
}

const runDir = join(ROOT, 'runs', values.run);
if (existsSync(join(runDir, 'metrics.jsonl')) && !values.force) {
  console.error(
    `runs/${values.run} already has metrics; choose another --run name or pass --force`,
  );
  process.exit(1);
}

const dataDir = resolve(values.data);
const dataset = await loadDataset(dataDir);
const modelConfig = withVocab(preset, dataset.tokenizer.vocabSize);
const num = (v: string | undefined, fallback: number) => (v === undefined ? fallback : Number(v));
const D = DEFAULT_TRAIN_CONFIG;
const trainConfig: TrainConfig = {
  steps: num(values.steps, D.steps),
  batchSize: num(values.batch, D.batchSize),
  seqLen: num(values.seq, Math.min(D.seqLen, modelConfig.nCtx)),
  gradAccumSteps: num(values.accum, D.gradAccumSteps),
  lr: num(values.lr, D.lr),
  minLrRatio: num(values['min-lr-ratio'], D.minLrRatio),
  warmupSteps: num(values.warmup, D.warmupSteps),
  weightDecay: num(values.wd, D.weightDecay),
  gradClip: num(values.clip, D.gradClip),
  evalEvery: num(values['eval-every'], D.evalEvery),
  evalBatches:
    values['eval-batches'] === 'all'
      ? Number.POSITIVE_INFINITY
      : num(values['eval-batches'], D.evalBatches),
  ckptEvery: num(values['ckpt-every'], D.ckptEvery),
  layerStatsEvery: num(values['layer-stats-every'], D.layerStatsEvery),
  seed: values.seed ?? D.seed,
};

const model = new GPT(modelConfig, { seed: values['model-seed'] });
const git = (...args: string[]) => {
  try {
    return execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
};
const metrics = new JsonlWriter(join(runDir, 'metrics.jsonl'));
const fmt = (n: number) => n.toLocaleString('en');
const duration = (ms: number) => {
  const s = Math.round(ms / 1000);
  return s >= 3600
    ? `${Math.floor(s / 3600)}h${String(Math.floor((s % 3600) / 60)).padStart(2, '0')}m`
    : `${Math.floor(s / 60)}m${String(s % 60).padStart(2, '0')}s`;
};

const printEvery = Number(values['print-every']);
const trainer = new Trainer(model, { train: dataset.train, val: dataset.val }, trainConfig, {
  onStep: (r) => {
    metrics.append(r);
    if (r.step % printEvery !== 0 && r.step !== trainConfig.steps) return;
    const eta = (r.elapsedMs / (r.step - startStep || 1)) * (trainConfig.steps - r.step);
    console.log(
      `step ${String(r.step).padStart(String(trainConfig.steps).length)}/${trainConfig.steps}  loss ${r.trainLoss.toFixed(4)}  ` +
        `lr ${r.lr.toExponential(2)}  grad ${r.gradNorm.toFixed(3)}${r.clipped ? '*' : ' '}  ` +
        `${fmt(Math.round(r.tokensPerSec))} tok/s  ${(r.stepMs / 1000).toFixed(1)} s/step  ETA ${duration(eta)}`,
    );
  },
  onEval: (r) => {
    metrics.append(r);
    console.log(
      `eval at step ${r.step}: val loss ${r.valLoss.toFixed(4)} (${fmt(r.valTokens)} tokens, ${(r.evalMs / 1000).toFixed(1)} s)`,
    );
  },
});
const startStep = trainer.step;

await writeFileAtomic(
  join(runDir, 'config.json'),
  `${toJson(
    {
      run: values.run,
      createdAt: new Date().toISOString(),
      git: {
        sha: git('rev-parse', 'HEAD'),
        dirty: (git('status', '--porcelain', '--untracked-files=no') ?? '') !== '',
      },
      model: {
        preset: values.model,
        seed: values['model-seed'],
        config: modelConfig,
        params: model.paramCount(),
      },
      train: trainConfig,
      data: {
        dir: relative(ROOT, dataDir),
        manifestHash: dataset.manifestHash,
        trainTokens: dataset.train.length,
        valTokens: dataset.val.length,
      },
      runtime: { node: process.version, platform: `${process.platform}-${process.arch}` },
    },
    2,
  )}\n`,
);

console.log(
  `Run ${values.run}: ${values.model} model (${fmt(model.paramCount())} params, vocab ${fmt(modelConfig.vocabSize)}), ` +
    `${fmt(dataset.train.length)} training tokens, ${trainConfig.steps} steps of ${trainConfig.batchSize}×${trainConfig.seqLen} tokens`,
);
let interrupts = 0;
process.on('SIGINT', () => {
  interrupts++;
  if (interrupts > 1) process.exit(130);
  console.log('\nStopping after this step (press Ctrl-C again to quit immediately)…');
  trainer.stop();
});

try {
  const outcome = await trainer.run();
  console.log(
    `${outcome === 'end' ? 'Finished' : 'Stopped'} at step ${trainer.step}, training time ${duration(trainer.elapsedMs)}. Metrics: ${relative(ROOT, metrics.path)}`,
  );
} catch (e) {
  if (e instanceof TrainingDivergedError) {
    console.error(`Training diverged: ${e.message}. Try a lower --lr or stronger --clip.`);
    process.exitCode = 1;
  } else throw e;
}
