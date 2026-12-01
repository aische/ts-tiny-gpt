import { describe, expect, it } from 'vitest';
import { noGrad } from '../../src/autograd/graph';
import { decodeSweep, encodeSweep } from '../../src/interp/neuron-store';
import {
  conceptScore,
  context,
  mostActive,
  neuronIndex,
  neuronValues,
  rankTokens,
  sweep,
  sweepWindows,
} from '../../src/interp/neurons';
import { record } from '../../src/interp/recorder';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { Tokenizer } from '../../src/tokenizer/tokenizer';
import { Rng } from '../../src/util/rng';

const corpus =
  'Good morrow, cousin. Is the day so young? But new struck nine. Ay me! sad hours seem long. ';
const tokenizer = new Tokenizer(trainBpe(corpus.repeat(8), { vocabSize: 300 }));
const config = withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize);
const model = new GPT(config, { seed: 'neurons' });
// Larger weights make activations spread out (untrained GELU outputs are otherwise tiny).
for (const p of model.parameters())
  if (p.shape.length === 2)
    for (let i = 0; i < p.numel; i++) p.data[i] = (p.data[i] as number) * 12;
const tokens = Uint16Array.from(tokenizer.encode(corpus.repeat(9)));

describe('sweepWindows', () => {
  it('counts every position exactly once, each with at least minContext tokens before it in its window', () => {
    const rng = new Rng('windows');
    for (let trial = 0; trial < 200; trial++) {
      const seqLen = 2 + rng.int(20);
      const minContext = rng.int(seqLen);
      const length = 1 + rng.int(150);
      const counted = new Array(length).fill(0);
      for (const [w, win] of sweepWindows(length, seqLen, minContext).entries()) {
        expect(win.length).toBeLessThanOrEqual(seqLen);
        expect(win.start + win.length).toBeLessThanOrEqual(length);
        for (let t = Math.max(0, win.countFrom); t < win.length; t++) {
          counted[win.start + t]++;
          if (w > 0) expect(t).toBeGreaterThanOrEqual(minContext);
        }
      }
      expect(counted.every((c) => c === 1)).toBe(true);
    }
    expect(() => sweepWindows(10, 8, 8)).toThrow(/minContext/);
  });
});

describe('sweep', () => {
  const options = {
    layers: [0, 1],
    seqLen: 16,
    minContext: 4,
    batchSize: 3,
    topK: 5,
    bins: 10,
    range: [-0.2, 2] as [number, number],
  };

  it('equals a brute-force computation: top-k, statistics, histograms, token sums', () => {
    expect(tokens.length).toBeGreaterThan(200);
    const s = sweep(model, tokens, options);
    const { dFF } = config;
    const V = config.vocabSize;

    // Brute force: one window at a time (B = 1), every counted activation kept and sorted.
    const all: { v: number; pos: number; tok: number }[][] = Array.from(
      { length: 2 * dFF },
      () => [],
    );
    for (const w of sweepWindows(tokens.length, 16, 4)) {
      const ids = Array.from(tokens.subarray(w.start, w.start + w.length));
      const acts = new Map<number, Float32Array>();
      noGrad(() =>
        model.hooks.scoped(
          [
            [
              /mlp\.hook_post$/,
              (a, ctx) => void acts.set(ctx.layer as number, a.data.slice() as Float32Array),
            ],
          ],
          () => model.forward(ids, { B: 1, T: ids.length }),
        ),
      );
      for (let t = Math.max(0, w.countFrom); t < w.length; t++) {
        for (const [li, layer] of [0, 1].entries()) {
          for (let n = 0; n < dFF; n++) {
            all[li * dFF + n]?.push({
              v: (acts.get(layer) as Float32Array)[t * dFF + n] as number,
              pos: w.start + t,
              tok: ids[t] as number,
            });
          }
        }
      }
    }
    expect(s.tokens).toBe(tokens.length);
    for (let i = 0; i < 2 * dFF; i++) {
      const xs = all[i] as { v: number; pos: number; tok: number }[];
      const sorted = [...xs].sort((a, b) => b.v - a.v || a.pos - b.pos).slice(0, 5);
      expect(Array.from(s.topValues.subarray(i * 5, i * 5 + 5))).toEqual(sorted.map((x) => x.v));
      expect(Array.from(s.topPositions.subarray(i * 5, i * 5 + 5))).toEqual(
        sorted.map((x) => x.pos),
      );
      const mean = xs.reduce((a, x) => a + x.v, 0) / xs.length;
      expect(s.mean[i]).toBeCloseTo(mean, 9);
      expect(s.std[i]).toBeCloseTo(
        Math.sqrt(xs.reduce((a, x) => a + (x.v - mean) ** 2, 0) / xs.length),
        9,
      );
      expect(s.fracPositive[i]).toBe(xs.filter((x) => x.v > 0).length / xs.length);
      expect(s.min[i]).toBe(Math.min(...xs.map((x) => x.v)));
      expect(s.max[i]).toBe(Math.max(...xs.map((x) => x.v)));
      const hist = new Array(12).fill(0);
      for (const { v } of xs)
        hist[v < -0.2 ? 0 : v >= 2 ? 11 : 1 + Math.min(9, Math.floor((v + 0.2) / 0.22))]++;
      expect(Array.from(s.histogram.subarray(i * 12, i * 12 + 12))).toEqual(hist);
    }
    // Token sums for a few neurons (f32 accumulation: close, not bit-equal).
    for (const i of [0, 7, dFF + 3]) {
      const sums = new Float64Array(V);
      for (const { v, tok } of all[i] ?? []) sums[tok] = (sums[tok] as number) + v;
      for (let t = 0; t < V; t++) expect(s.tokenSums[i * V + t]).toBeCloseTo(sums[t] as number, 3);
    }
  });

  it('ranks tokens by mean activation among tokens seen often enough', () => {
    const s = sweep(model, tokens, options);
    const { top, bottom } = rankTokens(s, 1, 9, { minCount: 3, k: 4 });
    const i = neuronIndex(s, 1, 9);
    const expected = [...Array(config.vocabSize).keys()]
      .filter((t) => (s.tokenCounts[t] as number) >= 3)
      .map((t) => ({
        token: t,
        mean: (s.tokenSums[i * config.vocabSize + t] as number) / (s.tokenCounts[t] as number),
      }))
      .sort((a, b) => b.mean - a.mean || a.token - b.token);
    expect(top.map((r) => r.token)).toEqual(expected.slice(0, 4).map((r) => r.token));
    expect(bottom.map((r) => r.token)).toEqual(
      expected
        .slice(-4)
        .reverse()
        .map((r) => r.token),
    );
    expect(top.every((r) => r.count >= 3)).toBe(true);
    expect(() => neuronIndex(s, 3, 0)).toThrow(/no neuron/);
  });

  it('saves and loads a sweep for the Neuron Explorer, with the same answers', () => {
    const s = sweep(model, tokens, options);
    const saved = decodeSweep(
      encodeSweep(s, { rankK: 4, rankMinCount: 3, source: { note: 'test' } }),
    );
    expect(saved.meta).toMatchObject({
      layers: [0, 1],
      dFF: config.dFF,
      topK: 5,
      tokens: s.tokens,
      rankK: 4,
      source: { note: 'test' },
    });
    for (const [layer, n] of [
      [0, 0],
      [1, 9],
      [1, config.dFF - 1],
    ] as const) {
      const i = neuronIndex(s, layer, n);
      expect(saved.top(layer, n)).toEqual(
        Array.from({ length: 5 }, (_, j) => ({
          value: s.topValues[i * 5 + j],
          position: s.topPositions[i * 5 + j],
        })),
      );
      expect(saved.histogram(layer, n)).toEqual(
        Array.from(s.histogram.subarray(i * 12, i * 12 + 12)),
      );
      const st = saved.stats(layer, n);
      expect(st.mean).toBeCloseTo(s.mean[i] as number, 6);
      expect(st.fracPositive).toBeCloseTo(s.fracPositive[i] as number, 6);
      const ranks = rankTokens(s, layer, n, { k: 4, minCount: 3 });
      expect(saved.tokenRanks(layer, n).top.map((r) => r.token)).toEqual(
        ranks.top.map((r) => r.token),
      );
      expect(saved.tokenRanks(layer, n).bottom.map((r) => r.count)).toEqual(
        ranks.bottom.map((r) => r.count),
      );
    }
    expect(saved.statForLayer(1, 'max')).toHaveLength(config.dFF);
  });

  it('extracts the context around a position', () => {
    expect(context([10, 11, 12, 13, 14, 15], 3, 2, 1)).toEqual({ ids: [11, 12, 13, 14], at: 2 });
    expect(context([10, 11, 12], 0, 5, 5)).toEqual({ ids: [10, 11, 12], at: 0 });
  });
});

describe('conceptScore', () => {
  const groupA = ['Good morrow, cousin.', 'Is the day so young?', 'But new struck nine.', 'Ay me!'];
  const groupB = ['sad hours seem long.', 'Good morrow.', 'the day', 'cousin, so young'];

  it('reports sample sizes, means, effect size, a permutation p-value and a bootstrap interval', () => {
    const c = conceptScore(model, tokenizer, 1, 5, groupA, groupB, { permutations: 2000 });
    expect(c.positive.n).toBe(4);
    expect(c.negative.n).toBe(4);
    expect(c.difference).toBeCloseTo(c.positive.mean - c.negative.mean, 12);
    expect(c.pValue).toBeGreaterThan(0);
    expect(c.pValue).toBeLessThanOrEqual(1);
    expect(c.ci95[0]).toBeLessThanOrEqual(c.ci95[1]);
    expect(c.positive.scores).toHaveLength(4);
    // Each text's score is its maximum activation of that neuron.
    const ids = tokenizer.encode(groupA[0] as string);
    const acts: number[] = [];
    noGrad(() =>
      model.hooks.scoped(
        [
          [
            'blocks.1.mlp.hook_post',
            (a) =>
              void acts.push(
                ...Array.from(
                  { length: ids.length },
                  (_, t) => a.data[t * config.dFF + 5] as number,
                ),
              ),
          ],
        ],
        () => model.forward(ids, { B: 1, T: ids.length }),
      ),
    );
    expect(c.positive.scores[0]).toBe(Math.max(...acts));
    // Same seed, same answer.
    expect(conceptScore(model, tokenizer, 1, 5, groupA, groupB, { permutations: 2000 })).toEqual(c);
  });

  it('finds no difference between identical groups', () => {
    const c = conceptScore(model, tokenizer, 0, 3, groupA, [...groupA], { permutations: 1000 });
    expect(c.difference).toBe(0);
    expect(c.effectSize).toBe(0);
    expect(c.pValue).toBe(1);
    expect(() => conceptScore(model, tokenizer, 0, 3, ['one'], groupA)).toThrow(/at least 2/);
  });
});

describe('probe helpers', () => {
  it('neuronValues reads one neuron at every token; mostActive ranks each layer’s neurons', () => {
    const store = record(model, tokenizer, ['Good morrow, cousin. Is the day'], {
      sites: /mlp\.hook_post$/,
    });
    const r = store.get('blocks.1.mlp.hook_post', 0);
    const values = neuronValues(r, 7);
    expect(values).toEqual(r.positions.map((_, p) => r.data[p * config.dFF + 7]));
    const ranked = mostActive(store.records, 3);
    expect(ranked.map((l) => l.layer)).toEqual([0, 1]);
    const layer1 = ranked[1]?.neurons ?? [];
    expect(layer1).toHaveLength(3);
    const maxes = Array.from({ length: config.dFF }, (_, n) => Math.max(...neuronValues(r, n)));
    const expected = [...maxes.keys()]
      .sort((a, b) => (maxes[b] as number) - (maxes[a] as number))
      .slice(0, 3);
    expect(layer1.map((x) => x.neuron)).toEqual(expected);
    expect(neuronValues(r, layer1[0]?.neuron as number)[layer1[0]?.position as number]).toBe(
      layer1[0]?.max,
    );
    expect(() => neuronValues(store.get('blocks.0.mlp.hook_post', 0), 999)).toThrow(/neuron 999/);
  });
});
