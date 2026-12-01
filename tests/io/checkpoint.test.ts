import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  CheckpointError,
  decodeCheckpoint,
  encodeCheckpoint,
  modelFromCheckpoint,
  restoreTrainer,
} from '../../src/io/checkpoint';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import {
  listCheckpoints,
  loadCheckpoint,
  resolveCheckpoint,
  saveCheckpoint,
} from '../../src/node/fs-checkpoint';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';
import type { TrainStepRecord } from '../../src/training/metrics';
import { DEFAULT_TRAIN_CONFIG, type TrainConfig, Trainer } from '../../src/training/trainer';
import { Rng } from '../../src/util/rng';

const V = TEST_TINY_CONFIG.vocabSize;
const tokens = (n: number, seed: string) => {
  const rng = new Rng(seed);
  return Uint16Array.from({ length: n }, () => rng.int(V));
};
const data = { train: tokens(2000, 'train'), val: tokens(300, 'val') };
const trainConfig: TrainConfig = {
  ...DEFAULT_TRAIN_CONFIG,
  steps: 20,
  batchSize: 4,
  seqLen: 8,
  gradAccumSteps: 2,
  warmupSteps: 3,
  lr: 1e-2,
  gradClip: 0.5, // clips on most steps, so clipping is part of what's compared
  evalEvery: 5,
  evalBatches: Number.POSITIVE_INFINITY,
  ckptEvery: 4,
  layerStatsEvery: 0,
  seed: 'resume-test',
};
const tokenizer = new Tokenizer(
  trainBpe('to be or not to be, that is the question. '.repeat(20), {
    vocabSize: 270,
    specialTokens: [END_OF_TEXT],
  }),
);

let dir: string;
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'ckpt-test-'));
});
afterEach(async () => {
  await rm(dir, { recursive: true, force: true });
});

const bits = (model: GPT) => model.parameters().map((p) => Array.from(p.data));

describe('checkpoint resume', () => {
  it('20 steps straight equal 10 steps, save, load into fresh objects, 10 more: bit-exact (f32)', async () => {
    // Uninterrupted run.
    const straightRecords: TrainStepRecord[] = [];
    const straight = new Trainer(new GPT(TEST_TINY_CONFIG, { seed: 'm' }), data, trainConfig, {
      onStep: (r) => straightRecords.push(r),
    });
    expect(await straight.run()).toBe('end');

    // Interrupted after step 10 (like Ctrl-C): the 'stopped' checkpoint is written to disk.
    const runDir = join(dir, 'run');
    const first: Trainer = new Trainer(
      new GPT(TEST_TINY_CONFIG, { seed: 'm' }),
      data,
      trainConfig,
      {
        onStep: (r) => {
          if (r.step === 10) first.stop();
        },
        onCheckpoint: async (t) => {
          await saveCheckpoint(
            runDir,
            t.step,
            encodeCheckpoint(t.model, { trainer: t, tokenizer }),
          );
        },
      },
    );
    expect(await first.run()).toBe('stopped');
    expect(await listCheckpoints(runDir)).toEqual(['step-000004', 'step-000008', 'step-000010']);

    // Fresh objects: a model with different initial weights and a new trainer.
    const ckpt = await loadCheckpoint(runDir);
    expect(ckpt.meta.training?.step).toBe(10);
    const resumedRecords: TrainStepRecord[] = [];
    const resumed = new Trainer(
      new GPT(ckpt.meta.model.config, { seed: 'something else' }),
      data,
      ckpt.meta.training?.config as TrainConfig,
      { onStep: (r) => resumedRecords.push(r) },
    );
    restoreTrainer(resumed, ckpt);
    expect(await resumed.run()).toBe('end');

    expect(bits(resumed.model)).toEqual(bits(straight.model));
    expect(resumed.optimizer.state()).toEqual(straight.optimizer.state());
    expect(resumed.getState().sampler).toEqual(straight.getState().sampler);
    expect(resumed.tokensSeen).toBe(straight.tokensSeen);
    const numbers = (r: TrainStepRecord) => [r.step, r.lr, r.trainLoss, r.gradNorm, r.clipped];
    expect(resumedRecords.map(numbers)).toEqual(straightRecords.slice(10).map(numbers));
  });

  it('refuses to resume with a different training or model config', async () => {
    const t = new Trainer(new GPT(TEST_TINY_CONFIG), data, trainConfig);
    t.trainStep();
    const ckpt = decodeCheckpoint(encodeCheckpoint(t.model, { trainer: t }));
    const other = new Trainer(new GPT(TEST_TINY_CONFIG), data, { ...trainConfig, lr: 1e-3 });
    expect(() => restoreTrainer(other, ckpt)).toThrow(/training config differs.*\(lr\)/);
    const wider = new Trainer(new GPT({ ...TEST_TINY_CONFIG, dFF: 32 }), data, trainConfig);
    expect(() => restoreTrainer(wider, ckpt)).toThrow(/model config differs.*\(dFF\)/);
    const weightsOnly = decodeCheckpoint(encodeCheckpoint(t.model));
    expect(() => restoreTrainer(other, weightsOnly)).toThrow(/no training state/);
  });

  it('round-trips the training config, including evalBatches = Infinity', () => {
    const t = new Trainer(new GPT(TEST_TINY_CONFIG), data, trainConfig);
    const meta = decodeCheckpoint(encodeCheckpoint(t.model, { trainer: t })).meta;
    expect(meta.training?.config).toEqual(trainConfig);
    expect(meta.training?.config.evalBatches).toBe(Number.POSITIVE_INFINITY);
  });
});

describe('checkpoint for inference', () => {
  it('loads standalone from model + tokenizer, without optimizer state', async () => {
    const model = new GPT(withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize), { seed: 'inference' });
    const trainer = new Trainer(model, data, trainConfig);
    trainer.trainStep();
    await saveCheckpoint(dir, 1, encodeCheckpoint(model, { trainer, tokenizer }));
    // Only what inference needs: no optimizer file at all.
    await rm(join(dir, 'step-000001', 'optimizer.safetensors'));

    const ckpt = await loadCheckpoint(dir, { optimizer: false });
    expect(ckpt.optimizer).toBeUndefined();
    const loaded = modelFromCheckpoint(ckpt);
    const ids = Array.from(ckpt.tokenizer?.encode('to be or not') ?? []);
    expect(ids).toEqual(tokenizer.encode('to be or not'));
    const T = ids.length;
    expect(Array.from(loaded.forward(ids, { B: 1, T }).logits.data)).toEqual(
      Array.from(model.forward(ids, { B: 1, T }).logits.data),
    );
    expect(ckpt.tokenizer?.decode(ids)).toBe('to be or not');
  });

  it('keeps the dtype of an f64 model', () => {
    const model = new GPT(TEST_TINY_CONFIG, { dtype: 'f64' });
    const loaded = modelFromCheckpoint(decodeCheckpoint(encodeCheckpoint(model)));
    expect(loaded.wte.dtype).toBe('f64');
    expect(bits(loaded)).toEqual(bits(model));
  });

  it('rejects files that are not a checkpoint of this format', () => {
    const files = encodeCheckpoint(new GPT(TEST_TINY_CONFIG));
    const broken = (meta: object) => () =>
      decodeCheckpoint({ ...files, 'meta.json': JSON.stringify(meta) });
    const meta = JSON.parse(files['meta.json']);
    expect(broken({ ...meta, format: 'other' })).toThrow(CheckpointError);
    expect(broken({ ...meta, version: 99 })).toThrow(/version 99 is not supported/);
  });
});

describe('checkpoint directories', () => {
  const files = () => encodeCheckpoint(new GPT(TEST_TINY_CONFIG), { tokenizer });

  it('points latest at the newest checkpoint, and a run dir resolves to it', async () => {
    await saveCheckpoint(dir, 5, files());
    await saveCheckpoint(dir, 10, files());
    expect((await readFile(join(dir, 'latest'), 'utf8')).trim()).toBe('step-000010');
    expect(await resolveCheckpoint(dir)).toBe(join(dir, 'step-000010'));
    expect(await resolveCheckpoint(join(dir, 'step-000005'))).toBe(join(dir, 'step-000005'));
    await expect(resolveCheckpoint(join(dir, 'nope'))).rejects.toThrow(/does not exist/);
  });

  it('never marks a half-written checkpoint as latest', async () => {
    await saveCheckpoint(dir, 10, files());
    // A write that fails part-way (the second file can't be written).
    await expect(
      saveCheckpoint(dir, 20, {
        'model.safetensors': new Uint8Array(16),
        'tokenizer.json': 42 as unknown as string,
        'meta.json': '{}',
      }),
    ).rejects.toThrow();
    expect((await readFile(join(dir, 'latest'), 'utf8')).trim()).toBe('step-000010');
    expect(existsSync(join(dir, 'step-000020'))).toBe(false);

    // A process killed mid-write leaves a temporary directory: ignored, then cleaned up.
    const stray = join(dir, '.tmp-step-000030-1-1');
    await mkdir(stray);
    await writeFile(join(stray, 'model.safetensors'), new Uint8Array(3));
    expect(await listCheckpoints(dir)).toEqual(['step-000010']);
    expect((await loadCheckpoint(dir)).dir).toBe(join(dir, 'step-000010'));
    await saveCheckpoint(dir, 40, files());
    expect(existsSync(stray)).toBe(false);
    expect(await listCheckpoints(dir)).toEqual(['step-000010', 'step-000040']);
  });

  it('replaces a checkpoint of the same step, and keeps only the last N when asked', async () => {
    for (const step of [1, 2, 3, 4]) await saveCheckpoint(dir, step, files(), { keepLast: 2 });
    expect(await listCheckpoints(dir)).toEqual(['step-000003', 'step-000004']);
    await saveCheckpoint(dir, 4, files(), { keepLast: 2 });
    expect(await listCheckpoints(dir)).toEqual(['step-000003', 'step-000004']);
    expect((await loadCheckpoint(dir)).meta.model.config).toEqual(TEST_TINY_CONFIG);
  });
});
