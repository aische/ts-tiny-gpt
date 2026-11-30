import { describe, expect, it } from 'vitest';
import { backward } from '../../src/autograd/graph';
import { add, mul, sum } from '../../src/autograd/ops';
import { AdamW } from '../../src/optim/adamw';
import { clipGradNorm, globalGradNorm } from '../../src/optim/clip';
import type { Optimizer } from '../../src/optim/optimizer';
import { constant, warmupCosine } from '../../src/optim/schedule';
import { SGD } from '../../src/optim/sgd';
import { fromArray, randn, type Tensor } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

const param = (values: number[], name?: string) => {
  const t = fromArray(values, undefined, 'f64');
  t.requiresGrad = true;
  if (name) t.name = name;
  return t;
};
const setGrad = (p: Tensor, values: number[]) => {
  p.grad = fromArray(values, undefined, 'f64');
};

describe('AdamW', () => {
  it('matches hand-computed values for two steps', () => {
    // lr 0.1, β = (0.9, 0.95), ε = 1e-8, weight decay 0.1.
    // Element 0, step 1 (g = 0.1): m = 0.01, v = 0.0005; m̂ = 0.01/0.1 = 0.1, v̂ = 0.0005/0.05 = 0.01,
    //   p = 1 − 0.1·(0.1/(0.1 + 1e-8) + 0.1·1) = 0.89000001.
    // Step 2 (g = −0.3): m = 0.9·0.01 − 0.03 = −0.021, v = 0.95·0.0005 + 0.05·0.09 = 0.004975,
    //   m̂ = −0.021/0.19, v̂ = 0.004975/0.0975. Remaining values computed independently in Python.
    const p = param([1, -2, 0.5]);
    const opt = new AdamW([p], { lr: 0.1, betas: [0.9, 0.95], eps: 1e-8, weightDecay: 0.1 });
    setGrad(p, [0.1, -0.2, 0.3]);
    opt.step();
    expect(p.get(0)).toBeCloseTo(0.89000001, 14);
    expect(p.get(1)).toBeCloseTo(-1.8800000049999999, 14);
    expect(p.get(2)).toBeCloseTo(0.39500000333333324, 14);

    setGrad(p, [-0.3, 0.1, 0]);
    opt.step();
    expect(p.get(0)).toBeCloseTo(0.930029584488624, 14);
    expect(p.get(1)).toBeCloseTo(-1.834363061852143, 14);
    expect(p.get(2)).toBeCloseTo(0.323185231859919, 14);

    const state = opt.state();
    expect(state.step).toBe(2);
    expect(state.m[0]?.[0]).toBeCloseTo(-0.021, 15);
    expect(state.v[0]?.[0]).toBeCloseTo(0.004975, 15);
  });

  it('equals textbook Adam when weight decay is 0', () => {
    const rng = new Rng('adam');
    const [b1, b2, eps, lr] = [0.9, 0.999, 1e-8, 0.01];
    const p = param([0.3, -1.2, 2.5, 0]);
    const ref = Array.from(p.data);
    const m = [0, 0, 0, 0];
    const v = [0, 0, 0, 0];
    const opt = new AdamW([p], { lr, betas: [b1, b2], eps });
    for (let t = 1; t <= 10; t++) {
      const g = Array.from({ length: 4 }, () => rng.normal());
      setGrad(p, g);
      opt.step();
      for (let i = 0; i < 4; i++) {
        m[i] = b1 * (m[i] as number) + (1 - b1) * (g[i] as number);
        v[i] = b2 * (v[i] as number) + (1 - b2) * (g[i] as number) ** 2;
        const update =
          (m[i] as number) / (1 - b1 ** t) / (Math.sqrt((v[i] as number) / (1 - b2 ** t)) + eps);
        ref[i] = (ref[i] as number) - lr * update;
      }
      for (let i = 0; i < 4; i++) expect(p.get(i)).toBeCloseTo(ref[i] as number, 13);
    }
  });

  it('applies weight decay per group: wd = 0 leaves parameters untouched by decay', () => {
    const decayed = param([2, -4]);
    const kept = param([2, -4]);
    const opt = new AdamW(
      [
        { params: [decayed], weightDecay: 0.5 },
        { params: [kept], weightDecay: 0 },
      ],
      { lr: 0.1 },
    );
    setGrad(decayed, [0, 0]); // zero gradient: only decay can move the parameter
    setGrad(kept, [0, 0]);
    opt.step();
    expect(Array.from(decayed.data)).toEqual([2 * (1 - 0.1 * 0.5), -4 * (1 - 0.1 * 0.5)]);
    expect(Array.from(kept.data)).toEqual([2, -4]);
  });

  it('skips parameters without a gradient', () => {
    const p = param([1, 2]);
    const opt = new AdamW([p], { lr: 0.1, weightDecay: 0.1 });
    opt.step();
    expect(Array.from(p.data)).toEqual([1, 2]);
  });

  it('continues bit-exactly after loadState(state())', () => {
    const rng = new Rng('resume');
    const grads = Array.from({ length: 4 }, () => Array.from({ length: 5 }, () => rng.normal()));
    const p1 = param([0.1, 0.2, 0.3, 0.4, 0.5]);
    const opt1 = new AdamW([p1], { lr: 0.05, weightDecay: 0.1 });
    for (const g of grads.slice(0, 3)) {
      setGrad(p1, g);
      opt1.step();
    }
    const p2 = param(Array.from(p1.data));
    const opt2 = new AdamW([p2], { lr: 0.05, weightDecay: 0.1 });
    opt2.loadState(opt1.state());
    setGrad(p1, grads[3] as number[]);
    setGrad(p2, grads[3] as number[]);
    opt1.step();
    opt2.step();
    expect(Array.from(p2.data)).toEqual(Array.from(p1.data));
    expect(opt2.stepCount).toBe(4);
  });

  it('rejects state that does not fit, and invalid settings', () => {
    const opt = new AdamW([param([1, 2], 'w')], { lr: 0.1 });
    expect(() => opt.loadState({ step: 1, m: [], v: [] })).toThrow(
      /has 0 parameters, optimizer has 1/,
    );
    expect(() =>
      opt.loadState({ step: 1, m: [new Float64Array(3)], v: [new Float64Array(3)] }),
    ).toThrow(/parameter 0 "w" has the wrong size/);
    expect(() => new AdamW([], { lr: -1 })).toThrow(RangeError);
    expect(() => new AdamW([], { lr: 0.1, betas: [1, 0.9] })).toThrow(/betas/);
    expect(() => opt.setLr(Number.NaN)).toThrow(RangeError);
  });
});

describe('SGD', () => {
  it('takes plain gradient steps, and momentum steps PyTorch-style', () => {
    const p = param([1, 1]);
    const plain = new SGD([p], { lr: 0.5 });
    setGrad(p, [2, -2]);
    plain.step();
    expect(Array.from(p.data)).toEqual([0, 2]);

    const q = param([0]);
    const withMomentum = new SGD([q], { lr: 1, momentum: 0.9 });
    setGrad(q, [1]);
    withMomentum.step(); // buf = 1
    withMomentum.step(); // buf = 0.9 + 1 = 1.9
    expect(q.get(0)).toBeCloseTo(-2.9, 15);
  });
});

describe('minimizing Σ(x − c)²', () => {
  const c = [3, -1, 0.5, 2];
  const minusC = fromArray(
    c.map((v) => -v),
    undefined,
    'f64',
  );

  function minimize(opt: Optimizer, x: Tensor, steps: number, schedule = constant(opt.lr)) {
    for (let s = 0; s < steps; s++) {
      opt.setLr(schedule(s));
      opt.zeroGrad();
      const d = add(x, minusC);
      backward(sum(mul(d, d)));
      opt.step();
    }
  }

  it('SGD converges to c', () => {
    const x = param([0, 0, 0, 0]);
    minimize(new SGD([x], { lr: 0.1 }), x, 200);
    for (let i = 0; i < 4; i++) expect(Math.abs(x.get(i) - (c[i] as number))).toBeLessThan(1e-4);
  });

  it('AdamW converges to c with a decaying learning rate', () => {
    const x = param([0, 0, 0, 0]);
    const steps = 2000;
    const opt = new AdamW([x], { lr: 0.1 });
    minimize(
      opt,
      x,
      steps,
      warmupCosine({ peak: 0.1, warmupSteps: 50, totalSteps: steps, minRatio: 0 }),
    );
    for (let i = 0; i < 4; i++) expect(Math.abs(x.get(i) - (c[i] as number))).toBeLessThan(1e-4);
  });
});

describe('gradient clipping', () => {
  it('computes the global norm over all parameters with gradients', () => {
    const a = param([0, 0]);
    const b = param([0]);
    const none = param([5]);
    setGrad(a, [3, 0]);
    setGrad(b, [4]);
    expect(globalGradNorm([a, b, none])).toBe(5);
  });

  it('scales only when the norm exceeds the maximum, and returns the original norm', () => {
    const a = param([0, 0]);
    setGrad(a, [3, 4]);
    expect(clipGradNorm([a], 10)).toBe(5);
    expect(Array.from(a.grad?.data ?? [])).toEqual([3, 4]);

    expect(clipGradNorm([a], 1)).toBe(5);
    expect(a.grad?.get(0)).toBeCloseTo(0.6, 15);
    expect(a.grad?.get(1)).toBeCloseTo(0.8, 15);
    expect(globalGradNorm([a])).toBeCloseTo(1, 15);
  });

  it('leaves non-finite gradients alone and reports the norm', () => {
    const a = param([0]);
    setGrad(a, [Number.NaN]);
    expect(clipGradNorm([a], 1)).toBeNaN();
    expect(() => clipGradNorm([a], 0)).toThrow(RangeError);
  });

  it('works on f32 gradients of a random tensor', () => {
    const t = randn([100], new Rng(1));
    t.grad = randn([100], new Rng(2));
    clipGradNorm([t], 0.5);
    expect(globalGradNorm([t])).toBeCloseTo(0.5, 5);
  });
});

describe('learning-rate schedules', () => {
  const peak = 3e-4;
  const lr = warmupCosine({ peak, warmupSteps: 100, totalSteps: 1000, minRatio: 0.1 });

  it('warms up linearly from near 0 to the peak', () => {
    expect(lr(0)).toBeCloseTo(peak / 101, 15);
    expect(lr(50)).toBeCloseTo((peak * 51) / 101, 15);
    expect(lr(100)).toBeCloseTo(peak, 15); // equal up to rounding (min + (peak − min)·1)
  });

  it('decays by cosine to peak · minRatio, then stays there', () => {
    expect(lr(550)).toBeCloseTo(peak * 0.1 + (peak * 0.9) / 2, 15); // halfway: cos(π/2) = 0
    expect(lr(1000)).toBeCloseTo(peak * 0.1, 15);
    expect(lr(5000)).toBeCloseTo(peak * 0.1, 15);
  });

  it('only increases during warmup and only decreases after', () => {
    for (let s = 1; s <= 100; s++) expect(lr(s)).toBeGreaterThan(lr(s - 1));
    for (let s = 101; s <= 1000; s++) expect(lr(s)).toBeLessThanOrEqual(lr(s - 1));
  });

  it('constant returns the same rate, and invalid settings are rejected', () => {
    expect(constant(0.01)(123)).toBe(0.01);
    expect(() => warmupCosine({ peak: 1, warmupSteps: 10, totalSteps: 10 })).toThrow(RangeError);
    expect(() => warmupCosine({ peak: 1, warmupSteps: 0, totalSteps: 10, minRatio: 2 })).toThrow(
      RangeError,
    );
  });
});
