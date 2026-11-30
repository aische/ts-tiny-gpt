import { describe, expect, it } from 'vitest';
import {
  allocate,
  arange,
  fromArray,
  full,
  ones,
  randn,
  scalar,
  Tensor,
  uniform,
  zeros,
} from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

describe('Tensor construction', () => {
  it('zeros / ones / full / scalar / arange give the right shape, dtype and values', () => {
    const z = zeros([2, 3]);
    expect(z.shape).toEqual([2, 3]);
    expect(z.dtype).toBe('f32');
    expect(z.data).toBeInstanceOf(Float32Array);
    expect(Array.from(z.data)).toEqual([0, 0, 0, 0, 0, 0]);

    expect(Array.from(ones([3], 'f64').data)).toEqual([1, 1, 1]);
    expect(ones([3], 'f64').data).toBeInstanceOf(Float64Array);
    expect(Array.from(full([2, 2], 7).data)).toEqual([7, 7, 7, 7]);

    const s = scalar(3.5);
    expect(s.shape).toEqual([]);
    expect(s.ndim).toBe(0);
    expect(s.item()).toBe(3.5);

    expect(Array.from(arange(5).data)).toEqual([0, 1, 2, 3, 4]);
  });

  it('accepts gradient options and a name', () => {
    const t = zeros([2], 'f32', { requiresGrad: true, name: 'w' });
    expect(t.requiresGrad).toBe(true);
    expect(t.grad).toBeNull();
    expect(t.name).toBe('w');
    expect(zeros([2]).requiresGrad).toBe(false);
  });

  it('wraps data without copying, and freezes the shape', () => {
    const data = new Float32Array(4);
    const t = new Tensor(data, [2, 2]);
    data[0] = 9;
    expect(t.get(0, 0)).toBe(9);
    expect(Object.isFrozen(t.shape)).toBe(true);
  });

  it('copies the shape it is given', () => {
    const shape = [2, 2];
    const t = zeros(shape);
    shape[0] = 5;
    expect(t.shape).toEqual([2, 2]);
  });

  it('rejects data that does not fit the shape, and invalid shapes', () => {
    expect(() => new Tensor(new Float32Array(5), [2, 3])).toThrow(
      /length 5 doesn't match shape \[2, 3\]/,
    );
    expect(() => zeros([2, -1])).toThrow(RangeError);
    expect(() => zeros([1.5])).toThrow(RangeError);
  });

  it('supports empty tensors', () => {
    expect(zeros([0]).numel).toBe(0);
    expect(zeros([2, 0]).toArray()).toEqual([[], []]);
  });
});

describe('fromArray', () => {
  it('infers the shape of nested arrays', () => {
    const t = fromArray([
      [
        [1, 2],
        [3, 4],
        [5, 6],
      ],
      [
        [7, 8],
        [9, 10],
        [11, 12],
      ],
    ]);
    expect(t.shape).toEqual([2, 3, 2]);
    expect(Array.from(t.data)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  });

  it('takes flat values with an explicit shape, a scalar, or a typed array', () => {
    expect(fromArray([1, 2, 3, 4, 5, 6], [2, 3]).toArray()).toEqual([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(fromArray(7).shape).toEqual([]);
    expect(fromArray(new Float64Array([1, 2]), undefined, 'f64').shape).toEqual([2]);
  });

  it('copies its input', () => {
    const source = new Float32Array([1, 2, 3]);
    const t = fromArray(source);
    source[0] = 99;
    expect(t.get(0)).toBe(1);
  });

  it('rounds to the requested precision', () => {
    expect(fromArray([0.1]).get(0)).toBe(Math.fround(0.1));
    expect(fromArray([0.1], undefined, 'f64').get(0)).toBe(0.1);
  });

  it('rejects ragged arrays, non-numbers and mismatched shapes', () => {
    expect(() => fromArray([[1, 2], [3]])).toThrow(
      /Ragged array: expected 2 items at \[1\], got 1/,
    );
    expect(() => fromArray([[1, 2], 3] as never)).toThrow(/Ragged/);
    expect(() => fromArray([['a']] as never)).toThrow(/Expected a number at \[0\]\[0\]/);
    expect(() => fromArray([1, 2, 3], [2, 2])).toThrow(/Got 3 values for shape \[2, 2\]/);
    expect(() =>
      fromArray(
        [
          [1, 2],
          [3, 4],
        ],
        [4],
      ),
    ).toThrow(/not both/);
  });

  it('round-trips through toArray', () => {
    const nested = [
      [1, 2, 3],
      [4, 5, 6],
    ];
    expect(fromArray(nested).toArray()).toEqual(nested);
    expect(fromArray(5).toArray()).toBe(5);
  });
});

describe('element access', () => {
  const t = fromArray(
    Array.from({ length: 24 }, (_, i) => i),
    [2, 3, 4],
  );

  it('uses row-major offsets: (i, j, k) is at i·12 + j·4 + k', () => {
    expect(t.get(1, 2, 3)).toBe(1 * 12 + 2 * 4 + 3);
    expect(t.get(0, 1, 0)).toBe(4);
    const u = t.clone();
    u.set([1, 0, 2], -1);
    expect(u.data[1 * 12 + 0 * 4 + 2]).toBe(-1);
  });

  it('rejects out-of-range and wrong-length indices', () => {
    expect(() => t.get(2, 0, 0)).toThrow(/out of range for shape \[2, 3, 4\]/);
    expect(() => t.get(0, 0, -1)).toThrow(RangeError);
    expect(() => t.get(0, 0, 1.5)).toThrow(RangeError);
    expect(() => t.get(0, 0)).toThrow(/has 2 dimensions/);
  });

  it('item() works for any single-element shape and rejects others', () => {
    expect(fromArray([[4]]).item()).toBe(4);
    expect(() => t.item()).toThrow(/exactly one element/);
  });

  it('reports numel and ndim', () => {
    expect(t.numel).toBe(24);
    expect(t.ndim).toBe(3);
  });
});

describe('copies', () => {
  it('clone copies data and shape but not gradient state', () => {
    const t = zeros([2], 'f64', { requiresGrad: true });
    t.grad = ones([2], 'f64');
    const c = t.clone();
    c.data[0] = 5;
    expect(t.data[0]).toBe(0);
    expect(c.dtype).toBe('f64');
    expect(c.requiresGrad).toBe(false);
    expect(c.grad).toBeNull();
  });

  it('toDtype converts precision in both directions', () => {
    const t64 = fromArray([0.1, 1 / 3], undefined, 'f64');
    const t32 = t64.toDtype('f32');
    expect(t32.dtype).toBe('f32');
    expect(t32.get(0)).toBe(Math.fround(0.1));
    expect(t32.toDtype('f64').get(1)).toBe(Math.fround(1 / 3));
  });

  it('allocate returns the right typed array', () => {
    expect(allocate('f32', 3)).toBeInstanceOf(Float32Array);
    expect(allocate('f64', 3)).toHaveLength(3);
  });
});

describe('random tensors', () => {
  it('randn is reproducible from the seed and has the requested statistics', () => {
    const a = randn([100, 100], new Rng(1), { std: 0.02 });
    const b = randn([100, 100], new Rng(1), { std: 0.02 });
    expect(a.data).toEqual(b.data);

    const values = Array.from(randn([20_000], new Rng(2), { mean: 3, std: 2, dtype: 'f64' }).data);
    const mean = values.reduce((s, v) => s + v, 0) / values.length;
    const std = Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length);
    expect(Math.abs(mean - 3)).toBeLessThan(0.05);
    expect(Math.abs(std - 2)).toBeLessThan(0.05);
  });

  it('uniform stays in [low, high)', () => {
    const t = uniform([10_000], new Rng(3), { low: -2, high: 5 });
    expect(Math.min(...t.data)).toBeGreaterThanOrEqual(-2);
    expect(Math.max(...t.data)).toBeLessThan(5);
  });

  it('passes gradient options through', () => {
    expect(randn([2], new Rng(1), { requiresGrad: true, name: 'wte' })).toMatchObject({
      requiresGrad: true,
      name: 'wte',
    });
  });
});

describe('toString', () => {
  it('shows dtype, shape and values', () => {
    const t = fromArray([
      [1, 2, 3],
      [4, 5.5, 0.1],
    ]);
    expect(t.toString()).toBe('Tensor f32 [2, 3]\n[[1, 2, 3],\n [4, 5.5, 0.1]]');
  });

  it('elides the middle of long dimensions and shows the name', () => {
    const t = arange(10);
    t.name = 'ids';
    expect(t.toString()).toBe('Tensor f32 [10] "ids"\n[0, 1, 2, ..., 7, 8, 9]');
  });

  it('formats scalars, empty tensors and non-finite values', () => {
    expect(scalar(2).toString()).toBe('Tensor f32 []\n2');
    expect(zeros([0]).toString()).toBe('Tensor f32 [0]\n[]');
    expect(fromArray([Number.NaN, Number.POSITIVE_INFINITY]).toString()).toBe(
      'Tensor f32 [2]\n[NaN, Infinity]',
    );
  });
});
