import { describe, expect, it } from 'vitest';
import { Rng } from '../../src/util/rng';

const draw = (rng: Rng, n: number, f: (r: Rng) => number = (r) => r.nextU32()) =>
  Array.from({ length: n }, () => f(rng));

const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
const std = (xs: number[]) => {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / xs.length);
};

describe('Rng determinism', () => {
  it('produces the pinned sequence for seed 42 (guards against algorithm changes)', () => {
    // If this fails, the generator changed and every recorded seed now means something else.
    expect(draw(new Rng(42), 5)).toEqual([
      2744100354, 4280054160, 190435234, 1164177511, 3760552665,
    ]);
    expect(draw(new Rng('hello'), 3)).toEqual([663201972, 2544521606, 1301584896]);
  });

  it('gives the same sequence for the same seed', () => {
    expect(draw(new Rng(7), 100)).toEqual(draw(new Rng(7), 100));
  });

  it('gives unrelated sequences for nearby seeds', () => {
    const a = draw(new Rng(1), 100);
    const b = draw(new Rng(2), 100);
    expect(a.filter((x, i) => x === b[i])).toHaveLength(0);
  });

  it('treats a number seed and its string form as the same seed', () => {
    expect(draw(new Rng(123), 10)).toEqual(draw(new Rng('123'), 10));
  });

  it('rejects seeds that are not safe integers', () => {
    expect(() => new Rng(1.5)).toThrow(RangeError);
    expect(() => new Rng(2 ** 60)).toThrow(RangeError);
    expect(() => new Rng(Number.NaN)).toThrow(RangeError);
  });
});

describe('Rng state', () => {
  it('continues the exact sequence after a JSON round-trip of getState()', () => {
    const r = new Rng('state');
    draw(r, 17);
    const restored = Rng.fromState(JSON.parse(JSON.stringify(r.getState())));
    expect(draw(restored, 50)).toEqual(draw(r, 50));
  });

  it('captures a pending Box–Muller spare value', () => {
    const r = new Rng('spare');
    r.normal(); // leaves the second value of the pair cached
    expect(r.getState().spare).not.toBeNull();
    const restored = Rng.fromState(r.getState());
    const next = (x: Rng) => draw(x, 5, (g) => g.normal());
    expect(next(restored)).toEqual(next(r));
  });

  it('rejects malformed state', () => {
    const good = new Rng(1).getState();
    expect(() => Rng.fromState({ ...good, s: [1, 2, 3] as unknown as typeof good.s })).toThrow(
      TypeError,
    );
    expect(() => Rng.fromState({ ...good, spare: 'x' as unknown as number })).toThrow(TypeError);
  });
});

describe('Rng.fork', () => {
  it('is deterministic and independent of how much the parent has drawn', () => {
    const parent = new Rng(5);
    const before = draw(parent.fork('init'), 20);
    draw(parent, 1000);
    expect(draw(parent.fork('init'), 20)).toEqual(before);
    expect(draw(new Rng(5).fork('init'), 20)).toEqual(before);
  });

  it('gives different streams for different names, and differs from the parent', () => {
    const parent = new Rng(5);
    const a = draw(parent.fork('a'), 50);
    const b = draw(parent.fork('b'), 50);
    expect(a).not.toEqual(b);
    expect(a).not.toEqual(draw(new Rng(5), 50));
  });

  it('records the derived key', () => {
    expect(new Rng(5).fork('data').fork('val').key).toBe('5/data/val');
  });
});

describe('Rng distributions', () => {
  const N = 100_000;

  it('uniform() is in [0, 1) with mean ≈ 0.5', () => {
    const xs = draw(new Rng('u'), N, (r) => r.uniform());
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...xs)).toBeLessThan(1);
    expect(Math.abs(mean(xs) - 0.5)).toBeLessThan(0.01);
  });

  it('normal() has mean ≈ 0 and std ≈ 1, and respects mean/std arguments', () => {
    const xs = draw(new Rng('n'), N, (r) => r.normal());
    expect(Math.abs(mean(xs))).toBeLessThan(0.02);
    expect(Math.abs(std(xs) - 1)).toBeLessThan(0.02);
    expect(xs.every(Number.isFinite)).toBe(true);

    const ys = draw(new Rng('n2'), N, (r) => r.normal(3, 0.5));
    expect(Math.abs(mean(ys) - 3)).toBeLessThan(0.01);
    expect(Math.abs(std(ys) - 0.5)).toBeLessThan(0.01);
  });

  it('int(n) covers every bucket roughly evenly', () => {
    const n = 10;
    const counts = new Array<number>(n).fill(0);
    const r = new Rng('i');
    for (let i = 0; i < N; i++) {
      const k = r.int(n);
      counts[k] = (counts[k] ?? 0) + 1;
    }
    for (const c of counts) expect(Math.abs(c - N / n)).toBeLessThan(0.05 * (N / n));
  });

  it('int(n) handles edge cases', () => {
    const r = new Rng('edge');
    expect(draw(r, 20, (g) => g.int(1))).toEqual(new Array(20).fill(0));
    const big = draw(r, 100, (g) => g.int(2 ** 32));
    expect(big.every((x) => Number.isInteger(x) && x >= 0 && x < 2 ** 32)).toBe(true);
    for (const bad of [0, -1, 2.5, 2 ** 32 + 1, Number.NaN]) {
      expect(() => r.int(bad)).toThrow(RangeError);
    }
  });
});

describe('Rng helpers', () => {
  it('shuffle() returns a deterministic permutation of the input', () => {
    const shuffled = new Rng('s').shuffle(Array.from({ length: 50 }, (_, i) => i));
    expect([...shuffled].sort((a, b) => a - b)).toEqual(Array.from({ length: 50 }, (_, i) => i));
    expect(shuffled).not.toEqual(Array.from({ length: 50 }, (_, i) => i));
    expect(new Rng('s').shuffle(Array.from({ length: 50 }, (_, i) => i))).toEqual(shuffled);
    expect(new Rng('s').shuffle([])).toEqual([]);
  });

  it('choiceWeighted() follows the weights and never picks zero-weight entries', () => {
    const weights = [1, 0, 3, 0, 6];
    const counts = new Array<number>(weights.length).fill(0);
    const r = new Rng('w');
    const N = 50_000;
    for (let i = 0; i < N; i++) {
      const k = r.choiceWeighted(weights);
      counts[k] = (counts[k] ?? 0) + 1;
    }
    expect(counts[1]).toBe(0);
    expect(counts[3]).toBe(0);
    expect(Math.abs((counts[0] ?? 0) / N - 0.1)).toBeLessThan(0.01);
    expect(Math.abs((counts[2] ?? 0) / N - 0.3)).toBeLessThan(0.01);
    expect(Math.abs((counts[4] ?? 0) / N - 0.6)).toBeLessThan(0.01);
  });

  it('choiceWeighted() accepts typed arrays and rejects invalid weights', () => {
    const r = new Rng('w2');
    expect(r.choiceWeighted(new Float32Array([0, 0, 2]))).toBe(2);
    expect(() => r.choiceWeighted([0, 0])).toThrow(RangeError);
    expect(() => r.choiceWeighted([])).toThrow(RangeError);
    expect(() => r.choiceWeighted([1, -1])).toThrow(RangeError);
    expect(() => r.choiceWeighted([1, Number.NaN])).toThrow(RangeError);
    expect(() => r.choiceWeighted([1, Number.POSITIVE_INFINITY])).toThrow(RangeError);
  });
});
