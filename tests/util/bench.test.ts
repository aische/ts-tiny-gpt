import { describe, expect, it } from 'vitest';
import { bench, formatBench } from '../../src/util/bench';

describe('bench', () => {
  it('runs warmup + iters times and returns ordered statistics', () => {
    let calls = 0;
    const r = bench(
      'loop',
      () => {
        calls++;
        let s = 0;
        for (let i = 0; i < 10_000; i++) s += i;
        if (s < 0) throw new Error('unreachable');
      },
      { warmup: 2, iters: 7 },
    );
    expect(calls).toBe(9);
    expect(r.iters).toBe(7);
    expect(r.minMs).toBeGreaterThanOrEqual(0);
    expect(r.minMs).toBeLessThanOrEqual(r.p50Ms);
    expect(r.p50Ms).toBeLessThanOrEqual(r.p90Ms);
    expect(r.p90Ms).toBeLessThanOrEqual(r.maxMs);
    expect(r.meanMs).toBeGreaterThanOrEqual(r.minMs);
    expect(r.meanMs).toBeLessThanOrEqual(r.maxMs);
  });

  it('rejects a non-positive iteration count', () => {
    expect(() => bench('x', () => {}, { iters: 0 })).toThrow(RangeError);
  });

  it('formats a readable summary', () => {
    const line = formatBench({
      name: 'matmul',
      iters: 10,
      meanMs: 1.2345,
      minMs: 1.1,
      maxMs: 2,
      p50Ms: 1.2,
      p90Ms: 1.4,
    });
    expect(line).toBe('matmul: mean 1.234 ms (min 1.100, p50 1.200, p90 1.400, n=10)');
  });
});
