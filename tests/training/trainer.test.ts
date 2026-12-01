import { describe, expect, it } from 'vitest';
import { TEST_TINY_CONFIG } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { warmupCosine } from '../../src/optim/schedule';
import type { EvalRecord, TrainStepRecord } from '../../src/training/metrics';
import {
  DEFAULT_TRAIN_CONFIG,
  type TrainConfig,
  Trainer,
  TrainingDivergedError,
  validateTrainConfig,
} from '../../src/training/trainer';
import { Rng } from '../../src/util/rng';

const V = TEST_TINY_CONFIG.vocabSize;
const tokens = (n: number, seed: string) => {
  const rng = new Rng(seed);
  return Uint16Array.from({ length: n }, () => rng.int(V));
};
const data = { train: tokens(2000, 'train'), val: tokens(300, 'val') };

const config = (overrides: Partial<TrainConfig> = {}): TrainConfig => ({
  ...DEFAULT_TRAIN_CONFIG,
  steps: 6,
  batchSize: 4,
  seqLen: 8,
  warmupSteps: 2,
  lr: 1e-2,
  evalEvery: 3,
  evalBatches: 2,
  ckptEvery: 0,
  layerStatsEvery: 2,
  seed: 'trainer-test',
  ...overrides,
});

describe('Trainer', () => {
  it('gradient accumulation over k micro-batches equals one full batch (f64)', () => {
    const run = (gradAccumSteps: number) => {
      const model = new GPT(TEST_TINY_CONFIG, { seed: 'accum', dtype: 'f64' });
      const trainer = new Trainer(model, data, config({ gradAccumSteps }));
      const records = [trainer.trainStep(), trainer.trainStep()];
      return { model, records };
    };
    const whole = run(1);
    for (const k of [2, 4]) {
      const split = run(k);
      split.records.forEach((r, i) => {
        expect(r.trainLoss).toBeCloseTo(whole.records[i]?.trainLoss as number, 12);
        expect(r.gradNorm).toBeCloseTo(whole.records[i]?.gradNorm as number, 12);
      });
      const a = whole.model.parameters();
      split.model.parameters().forEach((p, i) => {
        const q = a[i] as (typeof a)[number];
        for (let j = 0; j < p.numel; j++)
          expect(Math.abs((p.data[j] as number) - (q.data[j] as number))).toBeLessThan(1e-12);
      });
    }
  });

  it('records every spec §7.4 metric for each step and each evaluation', async () => {
    const steps: TrainStepRecord[] = [];
    const evals: EvalRecord[] = [];
    const trainer = new Trainer(new GPT(TEST_TINY_CONFIG, { seed: 'metrics' }), data, config(), {
      onStep: (r) => steps.push(r),
      onEval: (r) => evals.push(r),
    });
    expect(await trainer.run()).toBe('end');

    expect(steps.map((r) => r.step)).toEqual([1, 2, 3, 4, 5, 6]);
    for (const r of steps) {
      for (const key of [
        'lr',
        'trainLoss',
        'gradNorm',
        'paramNorm',
        'updateRatio',
        'tokensSeen',
        'tokensPerSec',
        'stepMs',
        'elapsedMs',
      ] as const) {
        expect(Number.isFinite(r[key])).toBe(true);
      }
      expect(r.tokensSeen).toBe(r.step * 4 * 8);
    }
    expect(steps[1]?.layerGradNorms && Object.keys(steps[1].layerGradNorms)).toEqual([
      'wte',
      'wpe',
      'blocks.0',
      'blocks.1',
      'ln_f',
    ]);
    expect(steps[0]?.layerGradNorms).toBeUndefined();
    // Evaluations at the start, every 3 steps, and at the end (step 6 is both).
    expect(evals.map((e) => e.step)).toEqual([0, 3, 6]);
    expect(evals[0]?.valLoss).toBeGreaterThan(Math.log(V) - 0.2); // untrained: about ln V
    expect(evals.every((e) => e.valTokens === 2 * 4 * 8)).toBe(true);
  });

  it('uses the warmup + cosine schedule for the learning rate', async () => {
    const lrs: number[] = [];
    const cfg = config();
    await new Trainer(new GPT(TEST_TINY_CONFIG), data, cfg, {
      onStep: (r) => lrs.push(r.lr),
    }).run();
    const schedule = warmupCosine({
      peak: cfg.lr,
      warmupSteps: cfg.warmupSteps,
      totalSteps: cfg.steps,
      minRatio: cfg.minLrRatio,
    });
    expect(lrs).toEqual([0, 1, 2, 3, 4, 5].map(schedule));
  });

  it('clips the gradient norm and reports the value before clipping', () => {
    const trainer = new Trainer(new GPT(TEST_TINY_CONFIG), data, config({ gradClip: 1e-3 }));
    const r = trainer.trainStep();
    expect(r.gradNorm).toBeGreaterThan(1e-3);
    expect(r.clipped).toBe(true);
    expect(
      new Trainer(new GPT(TEST_TINY_CONFIG), data, config({ gradClip: 0 })).trainStep().clipped,
    ).toBe(false);
  });

  it('stops after the current step when asked, and calls the checkpoint callback', async () => {
    const reasons: string[] = [];
    const trainer: Trainer = new Trainer(
      new GPT(TEST_TINY_CONFIG),
      data,
      config({ steps: 20, ckptEvery: 2 }),
      {
        onStep: (r) => {
          if (r.step === 5) trainer.stop();
        },
        onCheckpoint: (t, reason) => {
          reasons.push(`${reason}@${t.step}`);
        },
      },
    );
    expect(await trainer.run()).toBe('stopped');
    expect(trainer.step).toBe(5);
    expect(reasons).toEqual(['interval@2', 'interval@4', 'stopped@5']);
  });

  it('stops with a clear error when the loss stops being finite', () => {
    const model = new GPT(TEST_TINY_CONFIG);
    model.wte.data.fill(Number.NaN);
    expect(() => new Trainer(model, data, config()).trainStep()).toThrow(TrainingDivergedError);
    expect(() => new Trainer(model, data, config()).trainStep()).toThrow(
      /loss became NaN at step 1/,
    );
  });

  it('getState/setState capture step, tokens, time, optimizer and batch order', () => {
    const a = new Trainer(new GPT(TEST_TINY_CONFIG, { seed: 's' }), data, config());
    a.trainStep();
    a.trainStep();
    const state = a.getState();
    expect(state).toMatchObject({ step: 2, tokensSeen: 64 });
    expect(state.optimizer.step).toBe(2);
    expect(state.sampler.drawn).toBe(2);
  });
});

describe('validateTrainConfig', () => {
  it('rejects inconsistent settings with clear messages', () => {
    const nCtx = TEST_TINY_CONFIG.nCtx;
    expect(() => validateTrainConfig(config({ batchSize: 6, gradAccumSteps: 4 }), nCtx)).toThrow(
      /not divisible by gradAccumSteps 4/,
    );
    expect(() => validateTrainConfig(config({ seqLen: 32 }), nCtx)).toThrow(
      /exceeds the model's context length 16/,
    );
    expect(() => validateTrainConfig(config({ warmupSteps: 6 }), nCtx)).toThrow(/warmupSteps/);
    expect(() => validateTrainConfig(config({ steps: 0 }), nCtx)).toThrow(
      /steps must be a positive integer/,
    );
    expect(() =>
      validateTrainConfig(config({ evalBatches: Number.POSITIVE_INFINITY }), nCtx),
    ).not.toThrow();
  });
});
