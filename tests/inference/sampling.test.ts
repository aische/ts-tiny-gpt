import { describe, expect, it } from 'vitest';
import { argmax, distribution, sample } from '../../src/inference/sampling';
import { Rng } from '../../src/util/rng';

const softmax = (xs: number[]) => {
  const m = Math.max(...xs);
  const e = xs.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
};
const nonzero = (p: Float64Array) => [...p.keys()].filter((i) => (p[i] as number) > 0);
const randomLogits = (rng: Rng, V: number) => Array.from({ length: V }, () => 3 * rng.normal());

describe('distribution', () => {
  it('is the softmax of logits / temperature by default', () => {
    const logits = [2, -1, 0.5, 3, 0];
    for (const temperature of [0.5, 1, 2]) {
      const expected = softmax(logits.map((x) => x / temperature));
      const p = distribution(logits, { temperature });
      p.forEach((v, i) => {
        expect(v).toBeCloseTo(expected[i] as number, 14);
      });
    }
  });

  it('greedy (temperature 0) and top-k = 1 put all mass on the argmax, ties to the lower id', () => {
    const logits = [1, 4, 2, 4, -3];
    expect(argmax(logits)).toBe(1);
    for (const p of [distribution(logits, { temperature: 0 }), distribution(logits, { topK: 1 })]) {
      expect(Array.from(p)).toEqual([0, 1, 0, 0, 0]);
    }
  });

  it('top-k leaves exactly k nonzero probabilities: the k highest, ties broken by id', () => {
    const rng = new Rng('topk');
    for (let trial = 0; trial < 50; trial++) {
      const logits = randomLogits(rng, 40);
      const k = 1 + rng.int(40);
      const p = distribution(logits, { topK: k, temperature: 0.3 + rng.uniform() * 2 });
      const kept = nonzero(p);
      expect(kept.length).toBe(k);
      const threshold = Math.min(...kept.map((i) => logits[i] as number));
      expect(logits.filter((x) => x > threshold).length).toBe(k - 1);
      expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    }
    // Ties at the boundary: ids 1, 2 and 3 share the second-highest score.
    expect(nonzero(distribution([0, 2, 2, 2, 5], { topK: 3 }))).toEqual([1, 2, 4]);
  });

  it('top-p keeps the smallest set of most likely tokens with total probability ≥ p', () => {
    const rng = new Rng('topp');
    for (let trial = 0; trial < 200; trial++) {
      const logits = randomLogits(rng, 30);
      const topP = 0.05 + 0.95 * rng.uniform();
      const full = distribution(logits);
      const p = distribution(logits, { topP });
      const kept = nonzero(p);
      // The kept tokens are the most likely ones…
      const order = [...full.keys()].sort(
        (a, b) => (full[b] as number) - (full[a] as number) || a - b,
      );
      expect(kept.sort((a, b) => a - b)).toEqual(order.slice(0, kept.length).sort((a, b) => a - b));
      // …their mass reaches p, and one fewer would not.
      const mass = order.slice(0, kept.length).reduce((s, i) => s + (full[i] as number), 0);
      const less = mass - (full[order[kept.length - 1] as number] as number);
      expect(mass).toBeGreaterThanOrEqual(topP);
      expect(less).toBeLessThan(topP);
      // Renormalized in proportion to the original probabilities.
      for (const i of kept) expect(p[i]).toBeCloseTo((full[i] as number) / mass, 12);
    }
    const logits = [0.5, 0.3, 0.15, 0.05].map(Math.log);
    expect(nonzero(distribution(logits, { topP: 0.75 }))).toEqual([0, 1]);
    expect(nonzero(distribution(logits, { topP: 0.81 }))).toEqual([0, 1, 2]);
    expect(nonzero(distribution(logits, { topP: 0.1 }))).toEqual([0]);
    // Mass exactly p (four tokens of exactly 0.25): stop there, don't add a third.
    expect(nonzero(distribution([0, 0, 0, 0], { topP: 0.5 }))).toEqual([0, 1]);
    expect(nonzero(distribution([0, 0, 0, 0], { topP: 0.75 }))).toEqual([0, 1, 2]);
  });

  it('applies top-k before top-p, on the top-k renormalized probabilities', () => {
    // After top-k = 2 the probabilities are 0.625 / 0.375, so p = 0.6 keeps one token.
    const logits = [0.5, 0.3, 0.15, 0.05].map(Math.log);
    expect(nonzero(distribution(logits, { topK: 2, topP: 0.6 }))).toEqual([0]);
    expect(nonzero(distribution(logits, { topP: 0.6 }))).toEqual([0, 1]);
  });

  it('treats -Infinity as a masked token and rejects invalid input', () => {
    const p = distribution([0, Number.NEGATIVE_INFINITY, 0]);
    expect(Array.from(p)).toEqual([0.5, 0, 0.5]);
    expect(() => distribution([])).toThrow(/no logits/);
    expect(() => distribution([0, Number.NaN])).toThrow(/logit 1 is NaN/);
    expect(() => distribution([0, Number.POSITIVE_INFINITY])).toThrow(/Infinity/);
    expect(() => distribution([Number.NEGATIVE_INFINITY])).toThrow(/every logit/);
    expect(() => distribution([0, 1], { temperature: -1 })).toThrow(/temperature/);
    expect(() => distribution([0, 1], { topK: 0 })).toThrow(/topK/);
    expect(() => distribution([0, 1], { topK: 1.5 })).toThrow(/topK/);
    expect(() => distribution([0, 1], { topP: 0 })).toThrow(/topP/);
    expect(() => distribution([0, 1], { topP: 1.2 })).toThrow(/topP/);
  });
});

describe('sample', () => {
  it('matches the distribution over 100,000 draws (χ² test) and never draws a filtered token', () => {
    const logits = [1.2, 0.4, -0.3, 2.0, 0.9, -1.5, 0.1];
    const options = { temperature: 0.9, topK: 5, topP: 0.95 };
    const p = distribution(logits, options);
    const rng = new Rng('chi-square');
    const counts = new Array(logits.length).fill(0);
    const n = 100_000;
    for (let i = 0; i < n; i++) counts[sample(logits, { ...options, rng })]++;

    const kept = nonzero(p);
    for (let i = 0; i < logits.length; i++) if (!kept.includes(i)) expect(counts[i]).toBe(0);
    let chi2 = 0;
    for (const i of kept) chi2 += (counts[i] - n * (p[i] as number)) ** 2 / (n * (p[i] as number));
    // Critical value for p = 0.001 at kept.length - 1 degrees of freedom (here 4): 18.47.
    expect(kept.length).toBe(5);
    expect(chi2).toBeLessThan(18.47);
  });

  it('is reproducible: same seed → same tokens; greedy uses no randomness', () => {
    const rng = new Rng('logits');
    const steps = Array.from({ length: 30 }, () => randomLogits(rng, 50));
    const draw = (seed: string) => {
      const r = new Rng(seed);
      return steps.map((logits) =>
        sample(logits, { temperature: 1.1, topK: 20, topP: 0.9, rng: r }),
      );
    };
    expect(draw('a')).toEqual(draw('a'));
    expect(draw('a')).not.toEqual(draw('b'));

    const r = new Rng('greedy');
    const before = r.getState();
    expect(steps.map((logits) => sample(logits, { temperature: 0, rng: r }))).toEqual(
      steps.map((logits) => argmax(logits)),
    );
    expect(r.getState()).toEqual(before);
  });

  it('gets more predictable as the temperature falls (entropy decreases)', () => {
    const logits = randomLogits(new Rng('entropy'), 100);
    const entropy = (p: Float64Array) => -p.reduce((s, x) => (x > 0 ? s + x * Math.log(x) : s), 0);
    const h = [2, 1, 0.5, 0.25].map((temperature) =>
      entropy(distribution(logits, { temperature })),
    );
    for (let i = 1; i < h.length; i++) expect(h[i]).toBeLessThan(h[i - 1] as number);
    expect(entropy(distribution(logits, { temperature: 0 }))).toBeCloseTo(0, 15);
  });
});
