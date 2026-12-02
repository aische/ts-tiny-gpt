import { describe, expect, it } from 'vitest';
import { cpuBackend, getBackend, setBackend } from '../../src/tensor/backend';
import { add, addBias, axpy, mul, scale, sub } from '../../src/tensor/kernels/elementwise';
import { gelu, geluBackward, geluDerivative, geluForward } from '../../src/tensor/kernels/gelu';
import { layerNormForward } from '../../src/tensor/kernels/layernorm';
import {
  batchedMatmul,
  batchedMatmulABt,
  batchedMatmulAtB,
  matmul,
  matmulABt,
  matmulAtB,
} from '../../src/tensor/kernels/matmul';
import { maxPerRow, mean, sum, sumRows } from '../../src/tensor/kernels/reduce';
import { causalSoftmax, softmaxRows } from '../../src/tensor/kernels/softmax';
import { crossEntropy } from '../../src/tensor/kernels/xent';
import { Rng } from '../../src/util/rng';

const f64 = (values: number[]) => Float64Array.from(values);
const randomArray = (rng: Rng, n: number) => Float64Array.from({ length: n }, () => rng.normal());

/** Naive reference: C[M,N] = A[M,K]·B[K,N] with explicit index formulas. */
function naiveMatmul(a: Float64Array, b: Float64Array, M: number, K: number, N: number) {
  const c = new Float64Array(M * N);
  for (let i = 0; i < M; i++)
    for (let j = 0; j < N; j++) {
      let s = 0;
      for (let k = 0; k < K; k++) s += (a[i * K + k] as number) * (b[k * N + j] as number);
      c[i * N + j] = s;
    }
  return c;
}

/** Transpose a [rows, cols] matrix. */
function transpose(x: Float64Array, rows: number, cols: number) {
  const t = new Float64Array(rows * cols);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) t[c * rows + r] = x[r * cols + c] as number;
  return t;
}

function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>, tol = 1e-12) {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i] as number;
    const e = expected[i] as number;
    if (Math.abs(a - e) > tol * Math.max(1, Math.abs(e))) {
      throw new Error(`index ${i}: got ${a}, expected ${e} (tolerance ${tol})`);
    }
  }
}

const SHAPES: [number, number, number][] = [
  [1, 1, 1],
  [1, 5, 1],
  [1, 1, 7],
  [1, 6, 9],
  [4, 1, 3],
  [3, 5, 2],
  [8, 8, 8],
  [17, 13, 11],
];

describe('matmul kernels', () => {
  it('multiply a known 2×2 example', () => {
    const out = new Float64Array(4);
    matmul(f64([1, 2, 3, 4]), f64([5, 6, 7, 8]), out, 2, 2, 2);
    expect(Array.from(out)).toEqual([19, 22, 43, 50]);
  });

  it('all three variants match the naive triple loop on many shapes', () => {
    const rng = new Rng('matmul');
    for (const [M, K, N] of SHAPES) {
      const a = randomArray(rng, M * K);
      const b = randomArray(rng, K * N);
      const expected = naiveMatmul(a, b, M, K, N);

      const c1 = new Float64Array(M * N);
      matmul(a, b, c1, M, K, N);
      expectClose(c1, expected);

      const c2 = new Float64Array(M * N);
      matmulABt(a, transpose(b, K, N), c2, M, K, N); // B stored as [N, K]
      expectClose(c2, expected);

      // Aᵀ·B with A stored as [K, M]: (Aᵀ)ᵀ = A, so C[M,N] = (stored)ᵀ · B
      const c3 = new Float64Array(M * N);
      matmulAtB(transpose(a, M, K), b, c3, K, M, N);
      expectClose(c3, expected);
    }
  });

  it('accumulate adds to the existing output', () => {
    const rng = new Rng('acc');
    const [M, K, N] = [3, 4, 5];
    const a = randomArray(rng, M * K);
    const b = randomArray(rng, K * N);
    const product = naiveMatmul(a, b, M, K, N);
    const start = randomArray(rng, M * N);
    const expected = start.map((v, i) => v + (product[i] as number));

    for (const run of [
      (out: Float64Array) => matmul(a, b, out, M, K, N, true),
      (out: Float64Array) => matmulABt(a, transpose(b, K, N), out, M, K, N, true),
      (out: Float64Array) => matmulAtB(transpose(a, M, K), b, out, K, M, N, true),
    ]) {
      const out = start.slice();
      run(out);
      expectClose(out, expected);
    }
  });

  it('overwrites stale output when not accumulating', () => {
    const out = f64([99, 99, 99, 99]);
    matmulAtB(f64([1, 0, 0, 1]), f64([1, 2, 3, 4]), out, 2, 2, 2);
    expect(Array.from(out)).toEqual([1, 2, 3, 4]);
  });

  it('works in f32 with small rounding error', () => {
    const rng = new Rng('f32');
    const [M, K, N] = [16, 128, 16];
    const a = randomArray(rng, M * K);
    const b = randomArray(rng, K * N);
    const out = new Float32Array(M * N);
    matmul(Float32Array.from(a), Float32Array.from(b), out, M, K, N);
    expectClose(out, naiveMatmul(a, b, M, K, N), 1e-5);
  });

  it('batched variants equal looping over the batch', () => {
    const rng = new Rng('batched');
    const [batch, M, K, N] = [3, 4, 5, 6];
    const a = randomArray(rng, batch * M * K);
    const b = randomArray(rng, batch * K * N);
    const expected = new Float64Array(batch * M * N);
    for (let i = 0; i < batch; i++) {
      expected.set(
        naiveMatmul(
          a.subarray(i * M * K, (i + 1) * M * K),
          b.subarray(i * K * N, (i + 1) * K * N),
          M,
          K,
          N,
        ),
        i * M * N,
      );
    }
    const perBatch = (x: Float64Array, size: number, rows: number, cols: number) => {
      const out = new Float64Array(x.length);
      for (let i = 0; i < batch; i++)
        out.set(transpose(x.subarray(i * size, (i + 1) * size), rows, cols), i * size);
      return out;
    };

    const c1 = new Float64Array(batch * M * N);
    batchedMatmul(a, b, c1, batch, M, K, N);
    expectClose(c1, expected);

    const c2 = new Float64Array(batch * M * N);
    batchedMatmulABt(a, perBatch(b, K * N, K, N), c2, batch, M, K, N);
    expectClose(c2, expected);

    const c3 = new Float64Array(batch * M * N);
    batchedMatmulAtB(perBatch(a, M * K, M, K), b, c3, batch, K, M, N);
    expectClose(c3, expected);
  });

  it('rejects wrong lengths and outputs that overlap an input', () => {
    expect(() =>
      matmul(new Float64Array(5), new Float64Array(6), new Float64Array(4), 2, 3, 2),
    ).toThrow(/matmul: A has length 5, expected 6/);
    const buf = new Float64Array(8);
    expect(() =>
      matmul(buf.subarray(0, 4), f64([1, 0, 0, 1]), buf.subarray(2, 6), 2, 2, 2),
    ).toThrow(/overlaps A/);
    // Adjacent but not overlapping views of one buffer are fine.
    expect(() =>
      matmul(buf.subarray(0, 4), f64([1, 0, 0, 1]), buf.subarray(4, 8), 2, 2, 2),
    ).not.toThrow();
  });
});

describe('elementwise kernels', () => {
  it('add, sub, mul and scale, including in place', () => {
    const a = f64([1, 2, 3]);
    const b = f64([10, 20, 30]);
    const out = new Float64Array(3);
    add(a, b, out);
    expect(Array.from(out)).toEqual([11, 22, 33]);
    sub(a, b, out);
    expect(Array.from(out)).toEqual([-9, -18, -27]);
    mul(a, b, out);
    expect(Array.from(out)).toEqual([10, 40, 90]);
    scale(a, 2, a); // in place
    expect(Array.from(a)).toEqual([2, 4, 6]);
  });

  it('axpy accumulates alpha·x into y', () => {
    const y = f64([1, 1]);
    axpy(0.5, f64([2, 4]), y);
    expect(Array.from(y)).toEqual([2, 3]);
  });

  it('addBias adds a vector to every row', () => {
    const out = new Float64Array(6);
    addBias(f64([1, 2, 3, 4, 5, 6]), f64([10, 20, 30]), out, 2, 3);
    expect(Array.from(out)).toEqual([11, 22, 33, 14, 25, 36]);
  });

  it('rejects mismatched lengths', () => {
    expect(() => add(f64([1]), f64([1, 2]), new Float64Array(2))).toThrow(/add: a has length 1/);
  });
});

describe('reductions', () => {
  it('sum, mean, sumRows and maxPerRow', () => {
    const x = f64([1, 2, 3, 4, 5, 6]);
    expect(sum(x)).toBe(21);
    expect(mean(x)).toBe(3.5);
    expect(() => mean(new Float64Array(0))).toThrow(RangeError);

    const cols = new Float64Array(3);
    sumRows(x, cols, 2, 3);
    expect(Array.from(cols)).toEqual([5, 7, 9]);
    sumRows(x, cols, 2, 3, true);
    expect(Array.from(cols)).toEqual([10, 14, 18]);

    const rowMax = new Float64Array(2);
    maxPerRow(f64([3, -1, 2, -5, -2, -9]), rowMax, 2, 3);
    expect(Array.from(rowMax)).toEqual([3, -2]);
  });
});

describe('softmax', () => {
  it('matches known values for [1, 2, 3]', () => {
    const out = new Float64Array(3);
    softmaxRows(f64([1, 2, 3]), out, 1, 3);
    expectClose(out, [0.09003057317038045, 0.24472847105479764, 0.6652409557748219], 1e-15);
  });

  it('rows sum to 1 and huge scores do not overflow', () => {
    const x = f64([1000, 1001, 1002, -1000, 0, 1000, 5, 5, 5]);
    const out = new Float64Array(9);
    softmaxRows(x, out, 3, 3);
    for (let r = 0; r < 3; r++) expect(sum(out.subarray(r * 3, r * 3 + 3))).toBeCloseTo(1, 14);
    expect(out.every(Number.isFinite)).toBe(true);
    expectClose(
      out.subarray(0, 3),
      [0.09003057317038045, 0.24472847105479764, 0.6652409557748219],
      1e-15,
    );
    expectClose(out.subarray(6, 9), [1 / 3, 1 / 3, 1 / 3], 1e-15);
  });

  it('works in place', () => {
    const x = f64([1, 2, 3]);
    softmaxRows(x, x, 1, 3);
    expect(sum(x)).toBeCloseTo(1, 15);
  });

  it('causal softmax is exactly zero above the diagonal and normalizes the rest', () => {
    const T = 4;
    const rng = new Rng('causal');
    const scores = randomArray(rng, 2 * T * T); // two stacked matrices
    const out = new Float64Array(scores.length);
    causalSoftmax(scores, out, T);
    for (let m = 0; m < 2; m++) {
      for (let i = 0; i < T; i++) {
        const row = out.subarray((m * T + i) * T, (m * T + i + 1) * T);
        for (let j = i + 1; j < T; j++) expect(row[j]).toBe(0);
        expect(sum(row)).toBeCloseTo(1, 14);
        // The visible part equals an ordinary softmax over columns 0..i.
        const visible = new Float64Array(i + 1);
        softmaxRows(scores.subarray((m * T + i) * T, (m * T + i) * T + i + 1), visible, 1, i + 1);
        expectClose(row.subarray(0, i + 1), visible, 1e-15);
      }
    }
    expect(out[0]).toBe(1); // the first token can only attend to itself
  });

  it('causal softmax rejects a length that is not a multiple of T²', () => {
    expect(() => causalSoftmax(new Float64Array(10), new Float64Array(10), 3)).toThrow(
      /multiple of T²/,
    );
  });
});

describe('GELU', () => {
  // Reference values computed independently in Python (math.tanh).
  const REFERENCE: [number, number][] = [
    [-3, -0.0036373920817729943],
    [-1, -0.1588080093917233],
    [0, 0],
    [1, 0.8411919906082768],
    [3, 2.996362607918227],
  ];

  it('matches reference values of the tanh approximation', () => {
    for (const [x, y] of REFERENCE) expect(gelu(x)).toBeCloseTo(y, 14);
  });

  it('stays within 5e-4 of the exact GELU x·Φ(x)', () => {
    // Exact values from Python: 0.5·x·(1 + erf(x/√2)).
    const exact: [number, number][] = [
      [-3, -0.00404969409489031],
      [-1, -0.15865525393145707],
      [1, 0.8413447460685429],
      [3, 2.99595030590511],
    ];
    for (const [x, y] of exact) expect(Math.abs(gelu(x) - y)).toBeLessThan(5e-4);
  });

  it('derivative matches central finite differences', () => {
    const h = 1e-6;
    for (let x = -6; x <= 6; x += 0.25) {
      const numeric = (gelu(x + h) - gelu(x - h)) / (2 * h);
      expect(Math.abs(geluDerivative(x) - numeric)).toBeLessThan(1e-8);
    }
  });

  it('array forms apply the scalar functions, with accumulate for backward', () => {
    const x = f64([-1, 0, 2]);
    const y = new Float64Array(3);
    geluForward(x, y);
    expectClose(y, [gelu(-1), 0, gelu(2)], 1e-15);

    const dy = f64([1, 2, 3]);
    const dx = f64([10, 10, 10]);
    geluBackward(x, dy, dx, true);
    expectClose(
      dx,
      [10 + geluDerivative(-1), 10 + 2 * geluDerivative(0), 10 + 3 * geluDerivative(2)],
      1e-15,
    );
    geluBackward(x, dy, dx);
    expectClose(dx, [geluDerivative(-1), 2 * geluDerivative(0), 3 * geluDerivative(2)], 1e-15);
  });
});

describe('layerNormForward', () => {
  it('normalizes [1, 2, 3, 4] to known values and records mean and rstd', () => {
    const out = new Float64Array(4);
    const mu = new Float64Array(1);
    const rstd = new Float64Array(1);
    layerNormForward(f64([1, 2, 3, 4]), f64([1, 1, 1, 1]), f64([0, 0, 0, 0]), out, mu, rstd, 1, 4);
    expectClose(
      out,
      [-1.3416354199689269, -0.447211806656309, 0.447211806656309, 1.3416354199689269],
      1e-14,
    );
    expect(mu[0]).toBe(2.5);
    expect(rstd[0]).toBeCloseTo(0.894423613312618, 14);
  });

  it('gives each row mean 0 and variance ≈ 1 with γ = 1, β = 0, then applies γ and β', () => {
    const rng = new Rng('ln');
    const [rows, cols] = [5, 64];
    const x = randomArray(rng, rows * cols).map((v) => 3 + 7 * v);
    const out = new Float64Array(rows * cols);
    const ones = new Float64Array(cols).fill(1);
    const zeros = new Float64Array(cols);
    layerNormForward(
      x,
      ones,
      zeros,
      out,
      new Float64Array(rows),
      new Float64Array(rows),
      rows,
      cols,
    );
    for (let r = 0; r < rows; r++) {
      const row = out.subarray(r * cols, (r + 1) * cols);
      expect(Math.abs(mean(row))).toBeLessThan(1e-12);
      expect(mean(row.map((v) => v * v))).toBeCloseTo(1, 5); // ε makes it slightly below 1
    }

    const scaled = new Float64Array(rows * cols);
    layerNormForward(
      x,
      new Float64Array(cols).fill(2),
      new Float64Array(cols).fill(-1),
      scaled,
      new Float64Array(rows),
      new Float64Array(rows),
      rows,
      cols,
    );
    expectClose(
      scaled,
      out.map((v) => 2 * v - 1),
      1e-12,
    );
  });
});

describe('crossEntropy', () => {
  it('equals ln V for uniform logits', () => {
    const V = 50;
    const { loss, count } = crossEntropy(new Float64Array(3 * V), [0, 7, 49], 3, V);
    expect(loss).toBeCloseTo(Math.log(V), 14);
    expect(count).toBe(3);
  });

  it('matches −log softmax computed directly, and stays finite for huge logits', () => {
    const logits = f64([1, 2, 3, 1000, 0, -1000]);
    const probs = new Float64Array(6);
    const { loss } = crossEntropy(logits, [2, 1], 2, 3, { probs });
    const row0 = -Math.log(0.6652409557748219);
    const row1 = 1000; // logsumexp ≈ 1000, minus logit 0
    expect(loss).toBeCloseTo((row0 + row1) / 2, 10);
    expectClose(
      probs.subarray(0, 3),
      [0.09003057317038045, 0.24472847105479764, 0.6652409557748219],
      1e-15,
    );
    expect(probs[3]).toBe(1);
  });

  it('skips rows with ignoreIndex in both the sum and the count', () => {
    const logits = f64([0, 0, 5, 0]);
    const { loss, count } = crossEntropy(logits, [1, -1], 2, 2, { ignoreIndex: -1 });
    expect(count).toBe(1);
    expect(loss).toBeCloseTo(Math.log(2), 14);
    expect(crossEntropy(logits, [-1, -1], 2, 2, { ignoreIndex: -1 }).loss).toBeNaN();
  });

  it('rejects targets outside the vocabulary', () => {
    expect(() => crossEntropy(new Float64Array(4), [0, 2], 2, 2)).toThrow(/target 2 in row 1/);
    expect(() => crossEntropy(new Float64Array(4), [0, 0.5], 2, 2)).toThrow(RangeError);
  });
});

describe('backend', () => {
  it('defaults to the CPU kernels and can be swapped', () => {
    const initial = getBackend();
    // TINYGPT_BACKEND=wasm (tests/setup/backend.ts) swaps the default for the whole suite.
    if (!process.env.TINYGPT_BACKEND) expect(initial).toBe(cpuBackend);
    const custom = { ...cpuBackend, name: 'custom' };
    setBackend(custom);
    expect(getBackend().name).toBe('custom');
    setBackend(initial);
    expect(getBackend()).toBe(initial);
  });
});
