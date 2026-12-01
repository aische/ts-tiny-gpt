/**
 * Does the whole pipeline learn? (spec §13 "Training tests", issue 505)
 *
 * Small, seeded learning runs of a few seconds each, so a broken gradient,
 * optimizer, schedule or batching shows up before hours of real training.
 * Tagged "slow": `pnpm test` runs them, `pnpm test:watch` and `pnpm test:fast` skip them.
 */
import { describe, expect, it } from 'vitest';
import { backward } from '../../src/autograd/graph';
import { type ModelConfig, TEST_TINY_CONFIG } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { defaultParamGroups } from '../../src/nn/module';
import { AdamW } from '../../src/optim/adamw';
import { clipGradNorm } from '../../src/optim/clip';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { Tokenizer } from '../../src/tokenizer/tokenizer';
import type { EvalRecord, TrainStepRecord } from '../../src/training/metrics';
import { DEFAULT_TRAIN_CONFIG, type TrainConfig, Trainer } from '../../src/training/trainer';
import { Rng } from '../../src/util/rng';

const V = TEST_TINY_CONFIG.vocabSize;
const LN_V = Math.log(V); // loss of a uniform guess: 4.16

const argmax = (xs: ArrayLike<number>) => {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if ((xs[i] as number) > (xs[best] as number)) best = i;
  return best;
};

/** Train with the full Trainer and collect its records. */
async function train(
  model: GPT,
  data: { train: ArrayLike<number>; val: ArrayLike<number> },
  overrides: Partial<TrainConfig>,
) {
  const steps: TrainStepRecord[] = [];
  const evals: EvalRecord[] = [];
  const trainer = new Trainer(
    model,
    data,
    { ...DEFAULT_TRAIN_CONFIG, ckptEvery: 0, layerStatsEvery: 0, ...overrides },
    { onStep: (r) => steps.push(r), onEval: (r) => evals.push(r) },
  );
  await trainer.run();
  return { steps, evals, trainer };
}

/**
 * A period-12 sequence over 8 token values. Token 6 occurs four times, followed
 * by 3, 2, 4 and 1, so the current token alone doesn't determine the next one:
 * the model has to use earlier context (attention), not just a bigram table.
 */
const pattern = (() => {
  const rng = new Rng('pattern');
  const period = Array.from({ length: 12 }, () => rng.int(8));
  return (n: number, offset = 0) =>
    Uint16Array.from({ length: n }, (_, i) => period[(i + offset) % 12] as number);
})();
const patternData = { train: pattern(3000), val: pattern(600, 5) };
const patternConfig: Partial<TrainConfig> = {
  steps: 300,
  batchSize: 8,
  seqLen: 16,
  warmupSteps: 10,
  evalEvery: 100,
  evalBatches: 2,
  seed: 'pattern',
};

describe('the training pipeline learns', { tags: ['slow'] }, () => {
  it('a repeating pattern that needs context: val loss from ln V to < 0.25 in 300 steps', async () => {
    const { evals } = await train(new GPT(TEST_TINY_CONFIG, { seed: 'pattern' }), patternData, {
      ...patternConfig,
      lr: 1e-2,
    });
    expect(evals.map((e) => e.step)).toEqual([0, 100, 200, 300]);
    expect(evals[0]?.valLoss).toBeCloseTo(LN_V, 1);
    const losses = evals.map((e) => e.valLoss);
    // Seeded run: 4.16 → 1.63 (step 100) → 0.56 → 0.09.
    for (let i = 1; i < losses.length; i++) {
      expect(losses[i]).toBeLessThan(losses[i - 1] as number);
    }
    expect(losses.at(-1)).toBeLessThan(0.25);
  });

  it('copying a random sequence: attention learns to look back exactly L positions', () => {
    // Episodes [a1 … a7, SEP, a1 … a7], fresh random tokens every step, so the
    // sequence can't be memorized: the second half is only predictable by copying.
    const L = 7;
    const T = 2 * L + 1;
    const B = 16;
    const SEP = 1;
    const IGNORE = -1;
    const rng = new Rng('copy');
    const batch = () => {
      const inputs = new Int32Array(B * T);
      const targets = new Int32Array(B * T).fill(IGNORE);
      for (let b = 0; b < B; b++) {
        const seq = Array.from({ length: L }, () => 2 + rng.int(V - 2));
        const episode = [...seq, SEP, ...seq];
        for (let t = 0; t < T; t++) {
          inputs[b * T + t] = episode[t] as number;
          // From SEP on, the next token is a copy of the token L positions back.
          if (t >= L && t < 2 * L) targets[b * T + t] = episode[t + 1] as number;
        }
      }
      return { inputs, targets };
    };

    const model = new GPT(TEST_TINY_CONFIG, { seed: 'copy' });
    const optimizer = new AdamW(defaultParamGroups(model, 0), { lr: 1e-2 });
    for (let step = 0; step < 300; step++) {
      optimizer.zeroGrad();
      const { inputs, targets } = batch();
      const { loss } = model.forward(inputs, { B, T, targets, ignoreIndex: IGNORE });
      if (!loss) throw new Error('no loss');
      backward(loss);
      clipGradNorm(model.parameters(), 1);
      optimizer.step();
    }

    // Held-out episodes: every copied token is predicted (seeded run: 112 / 112).
    const { inputs, targets } = batch();
    const patterns: Record<string, Float32Array | Float64Array> = {};
    const { logits } = model.forward(inputs, {
      B,
      T,
      hooks: [
        [
          /hook_pattern$/,
          (p, ctx) => {
            patterns[ctx.name] = p.data.slice();
            return undefined;
          },
        ],
      ],
    });
    let correct = 0;
    let total = 0;
    for (let i = 0; i < B * T; i++) {
      if (targets[i] === IGNORE) continue;
      total++;
      if (argmax(logits.data.subarray(i * V, (i + 1) * V)) === targets[i]) correct++;
    }
    expect(correct / total).toBeGreaterThanOrEqual(0.95);

    // And it's visible in the attention patterns: some head puts nearly all its
    // weight on position t − L (seeded run: both heads of block 0, ≥ 0.99).
    const H = TEST_TINY_CONFIG.nHead;
    const lookBack = Object.values(patterns).flatMap((p) =>
      Array.from({ length: H }, (_, h) => {
        let sum = 0;
        for (let b = 0; b < B; b++) {
          for (let t = L; t < 2 * L; t++) sum += p[((b * H + h) * T + t) * T + (t - L)] as number;
        }
        return sum / (B * L);
      }),
    );
    expect(Math.max(...lookBack)).toBeGreaterThan(0.9);
  });

  it('memorizes one Shakespeare passage of 64 tokens: loss < 0.05, greedy decoding reproduces it', async () => {
    const PASSAGE = `To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them.`;
    const tokenizer = new Tokenizer(trainBpe(PASSAGE, { vocabSize: 300 }));
    const T = 64;
    const ids = Uint16Array.from(tokenizer.encode(PASSAGE).slice(0, T + 1));
    expect(ids.length).toBe(T + 1);
    const config: ModelConfig = {
      vocabSize: tokenizer.vocabSize,
      nCtx: T,
      dModel: 32,
      nHead: 2,
      nLayer: 2,
      dFF: 128,
    };

    // T + 1 tokens and seqLen T leave exactly one window: every step sees the same batch.
    const { steps, trainer } = await train(
      new GPT(config, { seed: 'overfit' }),
      { train: ids, val: ids },
      {
        steps: 200,
        batchSize: 1,
        seqLen: T,
        warmupSteps: 10,
        lr: 1e-2,
        weightDecay: 0,
        evalEvery: 200,
        evalBatches: 1,
        seed: 'overfit',
      },
    );
    // Seeded run: 5.71 → 0.47 (step 25) → 0.006 (step 50) → 0.0006.
    expect(steps.at(-1)?.trainLoss).toBeLessThan(0.05);

    const out = [ids[0] as number];
    while (out.length < ids.length) out.push(argmax(trainer.model.predictNext(out.slice(-T))));
    expect(out).toEqual(Array.from(ids));
    expect(tokenizer.decode(out)).toBe(tokenizer.decode(Array.from(ids)));
    expect(tokenizer.decode(out)).toMatch(/^To be, or not to be, that is the question:\n/);
  });

  it('stays finite at 10× the default learning rate, and clipping helps there', async () => {
    const run = (gradClip: number) =>
      train(new GPT(TEST_TINY_CONFIG, { seed: 'pattern' }), patternData, {
        ...patternConfig,
        lr: 10 * DEFAULT_TRAIN_CONFIG.lr,
        gradClip,
      });
    const clipped = await run(DEFAULT_TRAIN_CONFIG.gradClip);
    const unclipped = await run(0);
    for (const { steps, evals } of [clipped, unclipped]) {
      expect(steps.every((r) => Number.isFinite(r.trainLoss) && Number.isFinite(r.gradNorm))).toBe(
        true,
      );
      expect(evals.at(-1)?.valLoss).toBeLessThan(LN_V / 2);
    }
    // Seeded run: val loss 0.16 with clipping, 0.57 without (gradient norms reach ~120).
    expect(clipped.steps.some((r) => r.clipped)).toBe(true);
    expect(clipped.evals.at(-1)?.valLoss).toBeLessThan(unclipped.evals.at(-1)?.valLoss as number);
  });
});
