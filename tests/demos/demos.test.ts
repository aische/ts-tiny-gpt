import { describe, expect, it } from 'vitest';
import {
  bigramCounts,
  bigramLoss,
  conditionalEntropy,
  countModelLoss,
  sampleBigram,
  trainBigram,
  unigramEntropy,
} from '../../src/demos/bigram';
import { trainXor } from '../../src/demos/xor';
import { constant } from '../../src/optim/schedule';
import { Rng } from '../../src/util/rng';

describe('XOR milestone', () => {
  it('learns XOR quickly and deterministically', () => {
    const a = trainXor({ steps: 300 });
    expect(a.accuracy).toBe(1);
    expect(a.losses.at(-1)).toBeLessThan(0.01);
    expect(a.losses[0]).toBeGreaterThan(0.5); // starts near ln 2 ≈ 0.69
    const b = trainXor({ steps: 300 });
    expect(b.losses).toEqual(a.losses);
  });
});

describe('bigram helpers', () => {
  // A deterministic cycle 0 → 1 → 2 → 0 …: each token fully determines the next.
  const cycle = Array.from({ length: 300 }, (_, i) => i % 3);

  it('count pairs and compute entropies', () => {
    const counts = bigramCounts([0, 1, 0, 1, 1], 2);
    expect(Array.from(counts)).toEqual([0, 2, 1, 1]); // 0→1 twice, 1→0 once, 1→1 once
    // Row 0 is certain (0 nats), row 1 is 50/50 (ln 2), weighted by 2 of 4 pairs each.
    expect(conditionalEntropy(counts, 2)).toBeCloseTo(Math.log(2) / 2, 14);
    expect(conditionalEntropy(bigramCounts(cycle, 3), 3)).toBe(0);
    expect(unigramEntropy([0, 0, 1, 1], 2)).toBeCloseTo(Math.log(2), 14);
  });

  it('smoothed count model gives unseen pairs a nonzero probability', () => {
    const counts = bigramCounts(cycle, 3);
    const seen = countModelLoss(counts, [0, 1, 2], 3, 0.1);
    const unseen = countModelLoss(counts, [0, 2], 3, 0.1);
    expect(seen).toBeLessThan(0.01);
    expect(Number.isFinite(unseen)).toBe(true);
    expect(unseen).toBeGreaterThan(5);
  });

  it('trains a bigram table from ln V towards the entropy bound', () => {
    const V = 3;
    const { W, history } = trainBigram(cycle, cycle, V, {
      steps: 200,
      batchSize: 64,
      schedule: constant(0.1),
      evalEvery: 100,
    });
    expect(history[0]?.trainLoss).toBeCloseTo(Math.log(V), 6);
    expect(bigramLoss(W, cycle)).toBeLessThan(0.01);
    // Sampling from the learned table follows the cycle.
    expect(sampleBigram(W, 0, 6, new Rng('s'))).toEqual([1, 2, 0, 1, 2, 0]);
  });
});
