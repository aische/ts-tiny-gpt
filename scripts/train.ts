/**
 * Train a GPT on a prepared dataset (issues 503, 504).
 *
 *   pnpm train --data data/prepared/tinyshakespeare-4k --run shakespeare-1
 *   pnpm train --resume checkpoints/shakespeare-1          (latest checkpoint of the run)
 *   pnpm train --resume checkpoints/shakespeare-1/step-000500
 *
 * Model: --model default|tiny (vocabulary from the dataset's tokenizer), --layers N and
 * --d-model D (multiple of 32; heads of 32 dimensions, d_ff = 4·D), --model-seed.
 * Training (defaults in DEFAULT_TRAIN_CONFIG): --steps --batch --seq --accum --lr
 * --min-lr-ratio --warmup --wd --clip --eval-every --eval-batches (a number or "all")
 * --ckpt-every --layer-stats-every --seed.
 * Speed: --backend workers|wasm|cpu (default workers: matmuls on all cores, bit-identical
 * results to cpu; wasm: WebAssembly SIMD on one thread, faster still but rounding
 * differently, issue 902), --threads N (default: all cores).
 * Other: --keep-last N (keep only the newest N checkpoints), --stop-after N (stop and save a
 * checkpoint after step N, like Ctrl-C; the schedule still runs to --steps), --print-every 1, --force.
 *
 * Writes runs/<run>/config.json, runs/<run>/metrics.jsonl and
 * checkpoints/<run>/step-NNNNNN/ (every --ckpt-every steps, at the end, and on Ctrl-C).
 * Ctrl-C stops after the current step and saves a checkpoint; press it again to quit
 * immediately (the previous checkpoint stays intact).
 *
 * --resume continues a run with its saved model and training settings (training
 * options can't be changed, so the result equals an uninterrupted run), reusing
 * its dataset unless --data is given. Metrics after the checkpoint's step are dropped.
 */
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { readFile, rm } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { encodeCheckpoint, restoreTrainer } from '../src/io/checkpoint';
import { DEFAULT_CONFIG, type ModelConfig, TEST_TINY_CONFIG, withVocab } from '../src/model/config';
import { GPT } from '../src/model/gpt';
import { listCheckpoints, loadCheckpoint, saveCheckpoint } from '../src/node/fs-checkpoint';
import { loadDataset } from '../src/node/fs-dataset';
import { writeFileAtomic } from '../src/node/fs-io';
import { JsonlWriter, toJson, truncateMetrics } from '../src/node/fs-metrics';
import { createWorkerBackend } from '../src/node/matmul-workers';
import { setBackend } from '../src/tensor/backend';
import { createWasmBackend } from '../src/tensor/wasm/backend';
import {
  DEFAULT_TRAIN_CONFIG,
  type TrainConfig,
  Trainer,
  TrainingDivergedError,
} from '../src/training/trainer';

const ROOT = join(import.meta.dirname, '..');
const TRAIN_OPTIONS = [
  'model',
  'layers',
  'd-model',
  'model-seed',
  'steps',
  'batch',
  'seq',
  'accum',
  'lr',
  'min-lr-ratio',
  'warmup',
  'wd',
  'clip',
  'eval-every',
  'eval-batches',
  'ckpt-every',
  'layer-stats-every',
  'seed',
] as const;
const { values } = parseArgs({
  options: {
    data: { type: 'string' },
    run: { type: 'string' },
    resume: { type: 'string' },
    model: { type: 'string' },
    layers: { type: 'string' },
    'd-model': { type: 'string' },
    'model-seed': { type: 'string' },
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
    backend: { type: 'string', default: 'workers' },
    threads: { type: 'string' },
    'keep-last': { type: 'string', default: '0' },
    'stop-after': { type: 'string' },
    'print-every': { type: 'string', default: '1' },
    force: { type: 'boolean', default: false },
  },
});
const fail = (message: string): never => {
  console.error(message);
  process.exit(1);
};

// --- What to train: a new run, or the continuation of a saved one ---
const ckpt = values.resume
  ? await loadCheckpoint(resolve(values.resume)).catch((e: Error) =>
      fail(`Cannot resume: ${e.message}`),
    )
  : undefined;
const saved = ckpt?.meta.training;
if (ckpt) {
  if (!saved) fail(`${values.resume} holds weights only, no training state to resume`);
  if (saved && saved.step >= saved.config.steps) {
    fail(
      `${relative(ROOT, ckpt.dir)} is the end of its run (step ${saved.step} of ${saved.config.steps})`,
    );
  }
  const changed = TRAIN_OPTIONS.filter((o) => values[o] !== undefined);
  if (changed.length > 0) {
    fail(
      `--resume continues the run with its saved settings; remove ${changed.map((o) => `--${o}`).join(', ')}`,
    );
  }
} else if (!values.data || !values.run) {
  fail(
    'Usage: pnpm train --data <prepared dataset dir> --run <name> [options]\n' +
      '       pnpm train --resume <checkpoint or checkpoints/<run> dir>',
  );
}
const run = (values.run ?? ckpt?.meta.run) as string;
if (!run) fail('The checkpoint has no run name; pass --run');

const dataArg = values.data ?? (ckpt?.meta.data?.dir ? join(ROOT, ckpt.meta.data.dir) : undefined);
if (!dataArg) fail('The checkpoint does not say which dataset it was trained on; pass --data');
const dataDir = resolve(dataArg as string);
const dataset = await loadDataset(dataDir);
if (ckpt && ckpt.meta.data?.manifestHash !== dataset.manifestHash && !values.force) {
  fail(
    `${relative(ROOT, dataDir)} is not the dataset this run was trained on (manifest hash differs); pass --force to continue anyway`,
  );
}

const presetName = values.model ?? 'default';
let modelConfig: ModelConfig;
if (ckpt) {
  modelConfig = ckpt.meta.model.config;
  if (modelConfig.vocabSize !== dataset.tokenizer.vocabSize) {
    fail(
      `The checkpoint's vocabulary (${modelConfig.vocabSize}) doesn't match the dataset's tokenizer (${dataset.tokenizer.vocabSize})`,
    );
  }
} else {
  const presets: Record<string, ModelConfig> = { default: DEFAULT_CONFIG, tiny: TEST_TINY_CONFIG };
  const preset =
    presets[presetName] ?? fail(`Unknown --model "${presetName}" (use default or tiny)`);
  modelConfig = withVocab(preset, dataset.tokenizer.vocabSize);
  // Shape overrides (issue 903): heads of 32 dimensions and d_ff = 4·d_model, as in the spec model.
  if (values.layers !== undefined) {
    const nLayer = Number(values.layers);
    if (!(Number.isInteger(nLayer) && nLayer >= 1)) fail(`--layers must be a positive integer`);
    modelConfig = { ...modelConfig, nLayer };
  }
  if (values['d-model'] !== undefined) {
    const dModel = Number(values['d-model']);
    if (!(Number.isInteger(dModel) && dModel >= 32 && dModel % 32 === 0))
      fail(`--d-model must be a multiple of 32`);
    modelConfig = { ...modelConfig, dModel, nHead: dModel / 32, dFF: 4 * dModel };
  }
}

const num = (v: string | undefined, fallback: number) => (v === undefined ? fallback : Number(v));
const D = DEFAULT_TRAIN_CONFIG;
const trainConfig: TrainConfig = saved?.config ?? {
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

// --- Output locations ---
const runDir = join(ROOT, 'runs', run);
const ckptDir = join(ROOT, 'checkpoints', run);
const metricsPath = join(runDir, 'metrics.jsonl');
if (!ckpt) {
  const existing = existsSync(metricsPath) || (await listCheckpoints(ckptDir)).length > 0;
  if (existing && !values.force) {
    fail(
      `Run "${run}" already has metrics or checkpoints; choose another --run name, --resume it, or pass --force to start over`,
    );
  }
  await rm(metricsPath, { force: true });
  await rm(ckptDir, { recursive: true, force: true });
}

const git = (...args: string[]) => {
  try {
    return execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
};
const gitInfo = {
  sha: git('rev-parse', 'HEAD'),
  dirty: (git('status', '--porcelain', '--untracked-files=no') ?? '') !== '',
};
const dataInfo = { dir: relative(ROOT, dataDir), manifestHash: dataset.manifestHash };

// Backends give bit-identical results, so they can differ between a run and its resume.
// wasm (issue 902) is faster still, but not bit-identical to the other two: resume a
// wasm run with wasm to keep it exact.
if (values.backend !== 'cpu' && values.backend !== 'workers' && values.backend !== 'wasm') {
  fail(`Unknown --backend "${values.backend}" (use workers, wasm or cpu)`);
}
const backend =
  values.backend === 'workers'
    ? await createWorkerBackend(values.threads ? { threads: Number(values.threads) } : {})
    : values.backend === 'wasm'
      ? createWasmBackend()
      : undefined;
if (backend) setBackend(backend);
const backendName = backend?.name ?? 'cpu';
const modelSeed = values['model-seed'] ?? 'gpt';
const model = new GPT(modelConfig, { seed: modelSeed, dtype: ckpt?.meta.model.dtype ?? 'f32' });

const fmt = (n: number) => n.toLocaleString('en');
const duration = (ms: number) => {
  const s = Math.round(ms / 1000);
  return s >= 3600
    ? `${Math.floor(s / 3600)}h${String(Math.floor((s % 3600) / 60)).padStart(2, '0')}m`
    : `${Math.floor(s / 60)}m${String(s % 60).padStart(2, '0')}s`;
};

const printEvery = Number(values['print-every']);
const keepLast = Number(values['keep-last']);
const stopAfter = values['stop-after'] === undefined ? undefined : Number(values['stop-after']);
let startStep = 0;
let startElapsed = 0;
const metrics = new JsonlWriter(metricsPath);
const trainer = new Trainer(model, { train: dataset.train, val: dataset.val }, trainConfig, {
  onStep: (r) => {
    metrics.append(r);
    if (r.step === stopAfter) trainer.stop();
    if (r.step % printEvery !== 0 && r.step !== trainConfig.steps) return;
    const msPerStep = (r.elapsedMs - startElapsed) / (r.step - startStep);
    console.log(
      `step ${String(r.step).padStart(String(trainConfig.steps).length)}/${trainConfig.steps}  loss ${r.trainLoss.toFixed(4)}  ` +
        `lr ${r.lr.toExponential(2)}  grad ${r.gradNorm.toFixed(3)}${r.clipped ? '*' : ' '}  ` +
        `${fmt(Math.round(r.tokensPerSec))} tok/s  ${(r.stepMs / 1000).toFixed(1)} s/step  ETA ${duration(msPerStep * (trainConfig.steps - r.step))}`,
    );
  },
  onEval: (r) => {
    metrics.append(r);
    console.log(
      `eval at step ${r.step}: val loss ${r.valLoss.toFixed(4)} (${fmt(r.valTokens)} tokens, ${(r.evalMs / 1000).toFixed(1)} s)`,
    );
  },
  onCheckpoint: async (t, reason) => {
    if (reason === 'stopped') console.log('Saving checkpoint…');
    const files = encodeCheckpoint(t.model, {
      trainer: t,
      tokenizer: dataset.tokenizer,
      run,
      data: dataInfo,
      git: gitInfo,
    });
    const dir = await saveCheckpoint(ckptDir, t.step, files, { keepLast });
    console.log(`checkpoint (${reason}): ${relative(ROOT, dir)}`);
  },
});

// --- Run record ---
const configPath = join(runDir, 'config.json');
if (ckpt) {
  restoreTrainer(trainer, ckpt);
  startStep = trainer.step;
  startElapsed = trainer.elapsedMs;
  const dropped = truncateMetrics(metricsPath, trainer.step);
  const config = existsSync(configPath) ? JSON.parse(await readFile(configPath, 'utf8')) : { run };
  config.resumes = [
    ...(config.resumes ?? []),
    {
      at: new Date().toISOString(),
      checkpoint: relative(ROOT, ckpt.dir),
      step: trainer.step,
      git: gitInfo,
      backend: backendName,
      droppedMetricLines: dropped,
    },
  ];
  await writeFileAtomic(configPath, `${toJson(config, 2)}\n`);
  console.log(
    `Resuming run ${run} from ${relative(ROOT, ckpt.dir)} at step ${trainer.step}/${trainConfig.steps}` +
      (dropped > 0 ? ` (dropped ${dropped} metric lines after that step)` : '') +
      `, backend ${backendName}`,
  );
} else {
  await writeFileAtomic(
    configPath,
    `${toJson(
      {
        run,
        createdAt: new Date().toISOString(),
        git: gitInfo,
        model: {
          preset: presetName,
          seed: modelSeed,
          config: modelConfig,
          params: model.paramCount(),
        },
        train: trainConfig,
        data: {
          ...dataInfo,
          trainTokens: dataset.train.length,
          valTokens: dataset.val.length,
        },
        runtime: {
          node: process.version,
          platform: `${process.platform}-${process.arch}`,
          backend: backendName,
        },
      },
      2,
    )}\n`,
  );
  console.log(
    `Run ${run}: ${presetName} model (${fmt(model.paramCount())} params, vocab ${fmt(modelConfig.vocabSize)}), ` +
      `${fmt(dataset.train.length)} training tokens, ${trainConfig.steps} steps of ${trainConfig.batchSize}×${trainConfig.seqLen} tokens, backend ${backendName}`,
  );
}

let interrupts = 0;
process.on('SIGINT', () => {
  interrupts++;
  if (interrupts > 1) process.exit(130);
  console.log(
    '\nStopping after this step to save a checkpoint (press Ctrl-C again to quit immediately)…',
  );
  trainer.stop();
});

try {
  const outcome = await trainer.run();
  console.log(
    `${outcome === 'end' ? 'Finished' : 'Stopped'} at step ${trainer.step}, training time ${duration(trainer.elapsedMs)}. ` +
      `Metrics: ${relative(ROOT, metricsPath)}` +
      (outcome === 'stopped'
        ? `. Continue with: pnpm train --resume ${relative(ROOT, ckptDir)}`
        : ''),
  );
} catch (e) {
  if (e instanceof TrainingDivergedError) {
    console.error(`Training diverged: ${e.message}. Try a lower --lr or stronger --clip.`);
    process.exitCode = 1;
  } else throw e;
}
