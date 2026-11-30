import { describe, expect, it } from 'vitest';
import {
  attend,
  attentionPattern,
  causalAttention,
  layerNorm,
  softmaxCrossEntropy,
} from '../../src/autograd/fused';
import { gradcheck } from '../../src/autograd/gradcheck';
import { backward } from '../../src/autograd/graph';
import { fromArray, ones, randn, type Tensor, zeros } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

const rng = new Rng('fused-test');
const r64 = (...shape: number[]) => randn(shape, rng, { dtype: 'f64' });

function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>, tol = 1e-12) {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i] as number;
    const e = expected[i] as number;
    if (Math.abs(a - e) > tol * Math.max(1, Math.abs(e)))
      throw new Error(`index ${i}: got ${a}, expected ${e}`);
  }
}

describe('layerNorm', () => {
  it('passes gradcheck for x, γ and β', () => {
    gradcheck((x, g, b) => layerNorm(x, g, b), [r64(3, 5), r64(5), r64(5)]);
    gradcheck((x, g, b) => layerNorm(x, g, b), [r64(2, 3, 6), r64(6), r64(6)]);
  });

  it('gives each row mean ≈ 0 and variance ≈ 1 with γ = 1, β = 0', () => {
    const x = r64(4, 32);
    for (let i = 0; i < x.numel; i++) x.data[i] = 5 + 3 * (x.data[i] as number);
    const y = layerNorm(x, ones([32], 'f64'), zeros([32], 'f64'));
    for (let r = 0; r < 4; r++) {
      const row = Array.from(y.data.slice(r * 32, (r + 1) * 32));
      const mean = row.reduce((s, v) => s + v, 0) / 32;
      const variance = row.reduce((s, v) => s + (v - mean) ** 2, 0) / 32;
      expect(Math.abs(mean)).toBeLessThan(1e-12);
      expect(variance).toBeCloseTo(1, 4); // slightly below 1 because of ε
    }
  });

  it('matches a direct computation', () => {
    const y = layerNorm(
      fromArray([[1, 2, 3, 4]], undefined, 'f64'),
      fromArray([1, 2, 1, 1], undefined, 'f64'),
      fromArray([0, 0, 0, 1], undefined, 'f64'),
    );
    const rstd = 1 / Math.sqrt(1.25 + 1e-5);
    expectClose(y.data, [-1.5 * rstd, -0.5 * rstd * 2, 0.5 * rstd, 1.5 * rstd + 1], 1e-14);
  });

  it('rejects parameters of the wrong shape', () => {
    expect(() => layerNorm(r64(2, 4), r64(3), r64(3))).toThrow(/needs γ and β of shape \[4\]/);
  });
});

describe('softmaxCrossEntropy', () => {
  it('passes gradcheck, with and without ignored rows', () => {
    gradcheck((logits) => softmaxCrossEntropy(logits, [0, 6, 3, 3]), [r64(4, 7)]);
    gradcheck((logits) => softmaxCrossEntropy(logits, [1, 2, 0, 4, 4, 5]), [r64(2, 3, 7)]);
    gradcheck(
      (logits) => softmaxCrossEntropy(logits, [2, -1, 5, -1], { ignoreIndex: -1 }),
      [r64(4, 7)],
    );
  });

  it('equals ln V for uniform logits', () => {
    const V = 50;
    expect(softmaxCrossEntropy(zeros([3, V], 'f64'), [0, 10, 49]).item()).toBeCloseTo(
      Math.log(V),
      14,
    );
  });

  it('gives ignored rows exactly zero gradient and averages over the rest', () => {
    const logits = r64(3, 5);
    logits.requiresGrad = true;
    const loss = softmaxCrossEntropy(logits, [1, -1, 4], { ignoreIndex: -1 });
    backward(loss);
    const g = logits.grad as Tensor;
    expect(Array.from(g.data.slice(5, 10))).toEqual([0, 0, 0, 0, 0]);
    // Each counted row's gradient is (p − onehot)/2, which sums to 0 over the row.
    for (const r of [0, 2]) {
      const rowSum = Array.from(g.data.slice(r * 5, (r + 1) * 5)).reduce((s, v) => s + v, 0);
      expect(Math.abs(rowSum)).toBeLessThan(1e-15);
    }
  });

  it('gradient is (softmax − onehot) / rows', () => {
    const logits = fromArray(
      [
        [0, 0],
        [Math.log(3), 0],
      ],
      undefined,
      'f64',
    );
    logits.requiresGrad = true;
    backward(softmaxCrossEntropy(logits, [0, 1]));
    // Row 0: p = [0.5, 0.5], target 0 → [-0.5, 0.5] / 2. Row 1: p = [0.75, 0.25], target 1 → [0.75, -0.75] / 2.
    expectClose(logits.grad?.data ?? [], [-0.25, 0.25, 0.375, -0.375], 1e-15);
  });
});

/** Naive attention for one (batch, head): plain loops over the formulas. */
function referenceAttention(q: Tensor, k: Tensor, v: Tensor): number[] {
  const [B, H, T, D] = q.shape as [number, number, number, number];
  const out: number[] = [];
  for (let b = 0; b < B; b++)
    for (let h = 0; h < H; h++)
      for (let i = 0; i < T; i++) {
        const scores: number[] = [];
        for (let j = 0; j <= i; j++) {
          let s = 0;
          for (let d = 0; d < D; d++) s += q.get(b, h, i, d) * k.get(b, h, j, d);
          scores.push(s / Math.sqrt(D));
        }
        const m = Math.max(...scores);
        const e = scores.map((s) => Math.exp(s - m));
        const z = e.reduce((a, x) => a + x, 0);
        for (let d = 0; d < D; d++) {
          let o = 0;
          for (let j = 0; j <= i; j++) o += ((e[j] as number) / z) * v.get(b, h, j, d);
          out.push(o);
        }
      }
  return out;
}

describe('causalAttention', () => {
  it('passes gradcheck for q, k and v', () => {
    gradcheck(causalAttention, [r64(2, 2, 4, 3), r64(2, 2, 4, 3), r64(2, 2, 4, 3)]);
    gradcheck(causalAttention, [r64(1, 1, 6, 2), r64(1, 1, 6, 2), r64(1, 1, 6, 2)]);
  });

  it('its two steps, attentionPattern and attend, each pass gradcheck', () => {
    gradcheck(attentionPattern, [r64(2, 2, 4, 3), r64(2, 2, 4, 3)]);
    gradcheck(attend, [r64(2, 2, 4, 4), r64(2, 2, 4, 3)]);
  });

  it('matches a naive loop implementation', () => {
    const [q, k, v] = [r64(2, 3, 5, 4), r64(2, 3, 5, 4), r64(2, 3, 5, 4)];
    expectClose(causalAttention(q, k, v).data, referenceAttention(q, k, v), 1e-12);
  });

  it('is causal: changing position j never affects outputs before j', () => {
    const [q, k, v] = [r64(1, 2, 6, 3), r64(1, 2, 6, 3), r64(1, 2, 6, 3)];
    const before = causalAttention(q, k, v);
    const j = 3;
    const k2 = k.clone();
    const v2 = v.clone();
    const q2 = q.clone();
    for (let h = 0; h < 2; h++)
      for (let d = 0; d < 3; d++) {
        k2.set([0, h, j, d], 100);
        v2.set([0, h, j, d], -100);
        q2.set([0, h, j, d], 42);
      }
    const after = causalAttention(q2, k2, v2);
    for (let h = 0; h < 2; h++)
      for (let i = 0; i < j; i++)
        for (let d = 0; d < 3; d++) expect(after.get(0, h, i, d)).toBe(before.get(0, h, i, d));
    expect(after.get(0, 0, j, 0)).not.toBe(before.get(0, 0, j, 0));
  });

  it('gives the first position its own value (it can only attend to itself)', () => {
    const [q, k, v] = [r64(1, 1, 3, 2), r64(1, 1, 3, 2), r64(1, 1, 3, 2)];
    const out = causalAttention(q, k, v);
    expect(out.get(0, 0, 0, 0)).toBe(v.get(0, 0, 0, 0));
    expect(out.get(0, 0, 0, 1)).toBe(v.get(0, 0, 0, 1));
  });

  it('agrees between f32 and f64 within 1e-5', () => {
    const [q, k, v] = [r64(2, 2, 8, 4), r64(2, 2, 8, 4), r64(2, 2, 8, 4)];
    expectClose(
      causalAttention(q.toDtype('f32'), k.toDtype('f32'), v.toDtype('f32')).data,
      causalAttention(q, k, v).data,
      1e-5,
    );
  });

  it('rejects mismatched shapes', () => {
    expect(() => causalAttention(r64(1, 1, 4, 2), r64(1, 1, 4, 3), r64(1, 1, 4, 2))).toThrow(
      /share a \[B, H, T, D\] shape/,
    );
    expect(() => causalAttention(r64(4, 2), r64(4, 2), r64(4, 2))).toThrow(RangeError);
  });
});
