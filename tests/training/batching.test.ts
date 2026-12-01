import { describe, expect, it } from 'vitest';
import { BatchSampler, evalBatches } from '../../src/training/batching';
import { Rng } from '../../src/util/rng';

/** Token ids equal to their position, so every batch shows where each window started. */
const positions = (n: number) => Uint16Array.from({ length: n }, (_, i) => i);

describe('BatchSampler', () => {
  it('builds windows whose targets are the inputs shifted by one', () => {
    const tokens = positions(500);
    const sampler = new BatchSampler(tokens, { batchSize: 4, seqLen: 8, rng: new Rng('shift') });
    const { inputs, targets, batchSize, seqLen } = sampler.next();
    expect([batchSize, seqLen, inputs.length, targets.length]).toEqual([4, 8, 32, 32]);
    for (let b = 0; b < 4; b++) {
      const row = (a: Int32Array) => Array.from(a.slice(b * 8, (b + 1) * 8));
      const start = row(inputs)[0] as number;
      expect(row(inputs)).toEqual(Array.from({ length: 8 }, (_, t) => start + t)); // a contiguous window
      expect(row(targets)).toEqual(Array.from({ length: 8 }, (_, t) => start + t + 1)); // shifted by one
    }
    expect(sampler.tokensPerBatch).toBe(32);
  });

  it('gives the same batches for the same seed', () => {
    const tokens = positions(1000);
    const a = new BatchSampler(tokens, { batchSize: 3, seqLen: 5, rng: new Rng('s') });
    const b = new BatchSampler(tokens, { batchSize: 3, seqLen: 5, rng: new Rng('s') });
    for (let i = 0; i < 5; i++) expect(a.next()).toEqual(b.next());
  });

  it('continues with exactly the same batches after its state is saved and restored', () => {
    const tokens = positions(1000);
    const original = new BatchSampler(tokens, { batchSize: 2, seqLen: 7, rng: new Rng('resume') });
    for (let i = 0; i < 3; i++) original.next();
    const state = JSON.parse(JSON.stringify(original.getState()));
    expect(state.drawn).toBe(3);

    const resumed = new BatchSampler(tokens, { batchSize: 2, seqLen: 7, rng: new Rng('ignored') });
    resumed.setState(state);
    for (let i = 0; i < 4; i++) expect(resumed.next()).toEqual(original.next());
  });

  it('never reads past the end, and reaches every valid start (fuzzed over small N)', () => {
    for (let T = 1; T <= 5; T++) {
      for (let N = T + 1; N <= T + 12; N++) {
        const sampler = new BatchSampler(positions(N), {
          batchSize: 8,
          seqLen: T,
          rng: new Rng(`f${T}-${N}`),
        });
        const starts = new Set<number>();
        for (let i = 0; i < 60; i++) {
          const { inputs, targets } = sampler.next();
          for (let b = 0; b < 8; b++) {
            starts.add(inputs[b * T] as number);
            expect(targets[b * T + T - 1]).toBeLessThanOrEqual(N - 1); // last target is inside the data
          }
        }
        expect([...starts].sort((x, y) => x - y)).toEqual(
          Array.from({ length: N - T }, (_, i) => i),
        );
      }
    }
  });

  it('rejects data too short for one window and invalid sizes', () => {
    expect(
      () => new BatchSampler(positions(8), { batchSize: 1, seqLen: 8, rng: new Rng(1) }),
    ).toThrow(/8 tokens can't fill a window of 8 \+ 1/);
    expect(
      () => new BatchSampler(positions(8), { batchSize: 0, seqLen: 2, rng: new Rng(1) }),
    ).toThrow(RangeError);
  });
});

describe('evalBatches', () => {
  it('covers the data with consecutive, non-overlapping windows, the last batch smaller', () => {
    const tokens = positions(43); // (43 − 1) / 5 → 8 windows; tokens 40..42 are left out
    const batches = [...evalBatches(tokens, 3, 5)];
    expect(batches.map((b) => b.batchSize)).toEqual([3, 3, 2]);
    const allInputs = batches.flatMap((b) => Array.from(b.inputs));
    const allTargets = batches.flatMap((b) => Array.from(b.targets));
    expect(allInputs).toEqual(Array.from({ length: 40 }, (_, i) => i));
    expect(allTargets).toEqual(Array.from({ length: 40 }, (_, i) => i + 1));
  });

  it('is deterministic and can be limited to the first batches', () => {
    const tokens = positions(200);
    expect([...evalBatches(tokens, 4, 6)]).toEqual([...evalBatches(tokens, 4, 6)]);
    const limited = [...evalBatches(tokens, 4, 6, 2)];
    expect(limited).toHaveLength(2);
    expect(limited).toEqual([...evalBatches(tokens, 4, 6)].slice(0, 2));
  });

  it('yields nothing when not even one window fits', () => {
    expect([...evalBatches(positions(5), 2, 5)]).toEqual([]);
  });
});
