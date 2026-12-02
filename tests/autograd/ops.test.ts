import { describe, expect, it } from 'vitest';
import { GradcheckError, gradcheck } from '../../src/autograd/gradcheck';
import { gradOf, record } from '../../src/autograd/graph';
import {
  add,
  embedding,
  gelu,
  matmul,
  matmulT,
  mean,
  mergeHeads,
  mul,
  permute,
  relu,
  reshape,
  scale,
  sliceLast,
  splitHeads,
  sum,
  transpose,
} from '../../src/autograd/ops';
import { fromArray, randn, type Tensor } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

const rng = new Rng('ops-test');
const r64 = (...shape: number[]) => randn(shape, rng, { dtype: 'f64' });

describe('gradcheck of every primitive op (f64)', () => {
  it('add: equal shapes and bias broadcast', () => {
    gradcheck(add, [r64(3), r64(3)]);
    gradcheck(add, [r64(2, 3, 4), r64(2, 3, 4)]);
    gradcheck(add, [r64(4, 3), r64(3)]);
    gradcheck(add, [r64(2, 3, 5), r64(5)]);
  });

  it('mul and scale', () => {
    gradcheck(mul, [r64(3), r64(3)]);
    gradcheck(mul, [r64(2, 4), r64(2, 4)]);
    gradcheck((a) => scale(a, -2.5), [r64(2, 3)]);
  });

  it('a tensor multiplied by itself gets both contributions', () => {
    gradcheck((a) => mul(a, a), [r64(5)]);
  });

  it('matmul, including leading batch dims and K = 1', () => {
    gradcheck(matmul, [r64(3, 4), r64(4, 5)]);
    gradcheck(matmul, [r64(2, 3, 4), r64(4, 2)]);
    gradcheck(matmul, [r64(3, 1), r64(1, 6)]);
  });

  it('matmulT', () => {
    gradcheck(matmulT, [r64(3, 4), r64(5, 4)]);
    gradcheck(matmulT, [r64(2, 3, 4), r64(6, 4)]);
  });

  it('reshape, permute, transpose, splitHeads, mergeHeads', () => {
    gradcheck((a) => reshape(a, [3, 4]), [r64(2, 6)]);
    gradcheck((a) => reshape(a, [-1]), [r64(2, 3)]);
    gradcheck((a) => permute(a, [2, 0, 1]), [r64(2, 3, 4)]);
    gradcheck((a) => transpose(a), [r64(3, 5)]);
    gradcheck((a) => transpose(a, 0, 2), [r64(2, 3, 4)]);
    gradcheck((a) => splitHeads(a, 2), [r64(2, 3, 8)]);
    gradcheck((a) => mergeHeads(a), [r64(2, 2, 3, 4)]);
  });

  it('sliceLast', () => {
    gradcheck((a) => sliceLast(a, 1, 3), [r64(4, 5)]);
    gradcheck((a) => sliceLast(a, 0, 2), [r64(2, 3, 6)]);
  });

  it('relu: values, and the gradient passes only where the input is positive', () => {
    // Inputs kept away from 0, where ReLU has a kink a finite difference would straddle.
    const x = r64(3, 5).data.map((v) => (Math.abs(v) < 0.05 ? v + 0.1 : v));
    const t = fromArray(Array.from(x), [3, 5], 'f64');
    gradcheck(relu, [t]);
    const y = relu(fromArray([-1, 0, 2], [3]));
    expect(Array.from(y.data)).toEqual([0, 0, 2]);
  });

  it('gelu, sum, mean', () => {
    gradcheck(gelu, [r64(4)]);
    gradcheck(gelu, [r64(2, 3, 4)]);
    gradcheck(sum, [r64(2, 3)]);
    gradcheck(mean, [r64(4, 5)]);
  });

  it('embedding, with repeated ids and a 2-D id shape', () => {
    gradcheck((W) => embedding(W, [1, 3, 1, 1, 0]), [r64(5, 3)]);
    gradcheck((W) => embedding(W, [4, 4, 2, 0], [2, 2]), [r64(5, 3)]);
  });

  it('a composition: mean(gelu(x·W + b))', () => {
    gradcheck((x, W, b) => mean(gelu(add(matmul(x, W), b))), [r64(2, 3, 4), r64(4, 6), r64(6)]);
  });
});

describe('gradcheck itself', () => {
  /** A deliberately wrong op: y = 2x, but backward claims dy/dx = -2. */
  function brokenDouble(x: Tensor): Tensor {
    const out = scale(x, 1); // any tensor of the right shape, outside the graph below
    out.data.set(x.data.map((v) => 2 * v));
    out.gradFn = null;
    return record(out, 'brokenDouble', [x], (g) => {
      const gx = gradOf(x).data;
      for (let i = 0; i < gx.length; i++) gx[i] = (gx[i] as number) - 2 * (g.data[i] as number);
    });
  }

  it('catches a backward with the wrong sign, naming the element', () => {
    expect(() => gradcheck(brokenDouble, [r64(2, 2)])).toThrow(GradcheckError);
    expect(() => gradcheck(brokenDouble, [r64(2, 2)])).toThrow(
      /input 0 \[2, 2\] at element \[\d, \d\]: analytic/,
    );
  });

  it('requires f64 inputs and an output that depends on them', () => {
    expect(() => gradcheck(gelu, [randn([2], rng)])).toThrow(/use f64 inputs/);
    expect(() => gradcheck(() => fromArray([1], undefined, 'f64'), [r64(2)])).toThrow(
      /does not depend/,
    );
  });

  it('checks a random sample of large inputs', () => {
    const result = gradcheck(gelu, [r64(40, 40)], { maxChecksPerInput: 50 });
    expect(result.checked).toBe(50);
    expect(result.maxAbsError).toBeLessThan(1e-8);
  });
});

describe('forward values', () => {
  it('add with a bias adds the vector to every row', () => {
    const out = add(
      fromArray([
        [1, 2],
        [3, 4],
      ]),
      fromArray([10, 20]),
    );
    expect(out.toArray()).toEqual([
      [11, 22],
      [13, 24],
    ]);
  });

  it('matmul and matmulT on a known example', () => {
    const a = fromArray([
      [1, 2],
      [3, 4],
    ]);
    expect(
      matmul(
        a,
        fromArray([
          [5, 6],
          [7, 8],
        ]),
      ).toArray(),
    ).toEqual([
      [19, 22],
      [43, 50],
    ]);
    expect(
      matmulT(
        a,
        fromArray([
          [5, 7],
          [6, 8],
        ]),
      ).toArray(),
    ).toEqual([
      [19, 22],
      [43, 50],
    ]);
  });

  it('matmul with a leading batch dim equals multiplying each batch separately', () => {
    const x = r64(3, 4, 5);
    const W = r64(5, 2);
    const batched = matmul(x, W);
    expect(batched.shape).toEqual([3, 4, 2]);
    for (let b = 0; b < 3; b++) {
      const xb = fromArray(x.data.slice(b * 20, (b + 1) * 20), [4, 5], 'f64');
      expect(Array.from(matmul(xb, W).data)).toEqual(
        Array.from(batched.data.slice(b * 8, (b + 1) * 8)),
      );
    }
  });

  it('transpose and permute move elements to the expected places', () => {
    expect(
      transpose(
        fromArray([
          [1, 2, 3],
          [4, 5, 6],
        ]),
      ).toArray(),
    ).toEqual([
      [1, 4],
      [2, 5],
      [3, 6],
    ]);
    const x = r64(2, 3, 4);
    const p = permute(x, [2, 0, 1]); // [4, 2, 3]
    expect(p.shape).toEqual([4, 2, 3]);
    expect(p.get(3, 1, 2)).toBe(x.get(1, 2, 3));
  });

  it('splitHeads puts embedding slice h of token t at [b, h, t]', () => {
    const [B, T, H, D] = [2, 3, 2, 4];
    const x = r64(B, T, H * D);
    const s = splitHeads(x, H);
    expect(s.shape).toEqual([B, H, T, D]);
    for (let b = 0; b < B; b++)
      for (let t = 0; t < T; t++)
        for (let h = 0; h < H; h++)
          for (let d = 0; d < D; d++) expect(s.get(b, h, t, d)).toBe(x.get(b, t, h * D + d));
    expect(Array.from(mergeHeads(s).data)).toEqual(Array.from(x.data));
  });

  it('reshape shares data and infers -1', () => {
    const x = r64(2, 6);
    const y = reshape(x, [3, -1]);
    expect(y.shape).toEqual([3, 4]);
    expect(y.data).toBe(x.data);
    expect(() => reshape(x, [5, -1])).toThrow(/can't infer/);
    expect(() => reshape(x, [-1, -1])).toThrow(/can't infer/);
    expect(() => reshape(x, [5, 2])).toThrow(/has 12 elements/);
  });

  it('embedding copies the looked-up rows and checks ids', () => {
    const W = fromArray([
      [0, 1],
      [2, 3],
      [4, 5],
    ]);
    expect(embedding(W, [2, 0, 2]).toArray()).toEqual([
      [4, 5],
      [0, 1],
      [4, 5],
    ]);
    expect(embedding(W, [1, 1, 0, 2], [2, 2]).shape).toEqual([2, 2, 2]);
    expect(() => embedding(W, [3])).toThrow(/id 3 at position 0 is outside 0..2/);
    expect(() => embedding(W, [0, 1], [3])).toThrow(/don't match/);
  });

  it('sliceLast copies a range of the last dimension and checks it', () => {
    const x = fromArray([
      [1, 2, 3, 4],
      [5, 6, 7, 8],
    ]);
    expect(sliceLast(x, 1, 3).toArray()).toEqual([
      [2, 3],
      [6, 7],
    ]);
    expect(() => sliceLast(x, 2, 2)).toThrow(/not a valid range/);
    expect(() => sliceLast(x, 0, 5)).toThrow(/not a valid range/);
  });

  it('sum and mean give scalars', () => {
    const x = fromArray([
      [1, 2],
      [3, 6],
    ]);
    expect(sum(x).shape).toEqual([]);
    expect(sum(x).item()).toBe(12);
    expect(mean(x).item()).toBe(3);
  });
});

describe('f32 versus f64', () => {
  it('every op gives the same forward values within 1e-5 relative', () => {
    const close = (f32: Tensor, f64: Tensor) => {
      for (let i = 0; i < f64.numel; i++) {
        const e = f64.data[i] as number;
        expect(Math.abs((f32.data[i] as number) - e)).toBeLessThanOrEqual(
          1e-5 * Math.max(1, Math.abs(e)),
        );
      }
    };
    const x = r64(2, 3, 8);
    const y = r64(2, 3, 8);
    const W = r64(8, 5);
    const Wt = r64(5, 8);
    const b = r64(8);
    const E = r64(10, 8);
    const ops: [string, (...t: Tensor[]) => Tensor, Tensor[]][] = [
      ['add', add, [x, y]],
      ['add bias', add, [x, b]],
      ['mul', mul, [x, y]],
      ['matmul', matmul, [x, W]],
      ['matmulT', matmulT, [x, Wt]],
      ['gelu', gelu, [x]],
      ['splitHeads', (t) => splitHeads(t, 2), [x]],
      ['sum', sum, [x]],
      ['mean', mean, [x]],
      ['embedding', (t) => embedding(t, [3, 9, 3]), [E]],
    ];
    for (const [, op, inputs] of ops) {
      close(op(...inputs.map((t) => t.toDtype('f32'))), op(...inputs));
    }
  });
});

describe('input validation', () => {
  it('rejects mixed dtypes and incompatible shapes with clear messages', () => {
    expect(() => add(r64(2), randn([2], rng))).toThrow(/different dtypes/);
    expect(() => add(r64(2, 3), r64(2))).toThrow(
      /must be equal, or the second must be a bias \[3\]/,
    );
    expect(() => mul(r64(2), r64(3))).toThrow(/shapes \[2\] and \[3\] differ/);
    expect(() => matmul(r64(2, 3), r64(4, 5))).toThrow(/needs b of shape \[3, N\]/);
    expect(() => matmulT(r64(2, 3), r64(5, 4))).toThrow(/needs b of shape \[N, 3\]/);
    expect(() => permute(r64(2, 3), [0, 0])).toThrow(/not a permutation/);
    expect(() => splitHeads(r64(2, 3, 7), 2)).toThrow(/divisible by 2/);
  });
});
