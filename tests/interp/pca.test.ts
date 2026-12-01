import { describe, expect, it } from 'vitest';
import { pca } from '../../src/interp/pca';
import { Rng } from '../../src/util/rng';

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] as number) * (b[i] as number);
  return s;
};

/** n points in d dimensions: mean + Σ_c sd_c · normal · axis_c + small noise. */
function synthetic(
  n: number,
  axes: number[][],
  sds: number[],
  mean: number[],
  noise: number,
  seed: string,
) {
  const rng = new Rng(seed);
  const d = mean.length;
  const data = new Float64Array(n * d);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) data[i * d + j] = (mean[j] as number) + noise * rng.normal();
    axes.forEach((axis, c) => {
      const z = (sds[c] as number) * rng.normal();
      for (let j = 0; j < d; j++)
        data[i * d + j] = (data[i * d + j] as number) + z * (axis[j] as number);
    });
  }
  return data;
}

describe('pca', () => {
  it('finds the axes of largest variance, in order, with their variances', () => {
    const s = Math.SQRT1_2;
    const u = [s, s, 0, 0];
    const v = [0, 0, s, -s];
    const data = synthetic(20_000, [u, v], [5, 2], [10, -3, 4, 1], 0.1, 'axes');
    const r = pca(data, 20_000, 4, 2);
    expect(Math.abs(dot(r.components[0] as Float64Array, u))).toBeGreaterThan(0.999);
    expect(Math.abs(dot(r.components[1] as Float64Array, v))).toBeGreaterThan(0.999);
    expect(r.variances[0]).toBeCloseTo(25, 0);
    expect(r.variances[1]).toBeCloseTo(4, 0);
    expect(r.totalVariance).toBeCloseTo(25 + 4 + 4 * 0.01, 0);
    [10, -3, 4, 1].forEach((m, j) => {
      expect(r.mean[j]).toBeCloseTo(m, 1);
    });
  });

  it('returns orthonormal components and projections with the right variance', () => {
    const rng = new Rng('random');
    const n = 500;
    const d = 12;
    const data = Float64Array.from({ length: n * d }, (_, i) => rng.normal() * (1 + (i % d)));
    const r = pca(data, n, d, 3);
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        expect(dot(r.components[a] as Float64Array, r.components[b] as Float64Array)).toBeCloseTo(
          a === b ? 1 : 0,
          6,
        );
      }
    }
    for (let c = 0; c < 3; c++) {
      let sum = 0;
      let sq = 0;
      for (let i = 0; i < n; i++) {
        const x = r.projections[i * 3 + c] as number;
        sum += x;
        sq += x * x;
      }
      expect(sum / n).toBeCloseTo(0, 8); // centered
      expect(sq / (n - 1)).toBeCloseTo(r.variances[c] as number, 6); // variance along the component
    }
    expect(r.variances[0]).toBeGreaterThanOrEqual(r.variances[1] as number);
    expect(r.variances[1]).toBeGreaterThanOrEqual(r.variances[2] as number);
  });

  it('is deterministic, signs included', () => {
    const data = synthetic(300, [[0.6, 0.8, 0]], [3], [0, 0, 0], 0.5, 'sign');
    const a = pca(data, 300, 3, 2);
    const b = pca(data, 300, 3, 2);
    expect(Array.from(a.projections)).toEqual(Array.from(b.projections));
    const c0 = a.components[0] as Float64Array;
    const biggest = Array.from(c0).reduce((m, x) => (Math.abs(x) > Math.abs(m) ? x : m), 0);
    expect(biggest).toBeGreaterThan(0);
  });

  it('rejects bad input', () => {
    expect(() => pca([1, 2, 3], 2, 2)).toThrow(/values/);
    expect(() => pca([1, 2], 1, 2)).toThrow(/2 rows/);
    expect(() => pca([1, 2, 3, 4], 2, 2, 3)).toThrow(/k must/);
  });
});
