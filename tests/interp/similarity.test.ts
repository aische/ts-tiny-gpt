import { describe, expect, it } from 'vitest';
import { record } from '../../src/interp/recorder';
import {
  contextualRepresentation,
  cosine,
  layerSweep,
  meanCenter,
  nearestNeighbours,
  sentenceRepresentations,
  sweepSites,
  tokenEmbedding,
  wordTokens,
} from '../../src/interp/similarity';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { Tokenizer } from '../../src/tokenizer/tokenizer';

const corpus = 'the king and the queen saw a dog and a cat. the lord is happy. ';
const tokenizer = new Tokenizer(trainBpe(corpus.repeat(20), { vocabSize: 300 }));
const model = new GPT(withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize), { seed: 'similarity' });
const d = model.config.dModel;

describe('cosine', () => {
  it('is 1 for a vector with itself, 0 for orthogonal vectors, −1 for opposite ones', () => {
    const v = [0.3, -1.2, 2.5, 0.01];
    expect(cosine(v, v)).toBeCloseTo(1, 15);
    expect(cosine([1, 0, 0], [0, 1, 0])).toBe(0);
    expect(cosine([1, 2, 0], [-2, 1, 5])).toBe(0);
    expect(
      cosine(
        v,
        v.map((x) => -x),
      ),
    ).toBeCloseTo(-1, 15);
    expect(
      cosine(
        v,
        v.map((x) => 7 * x),
      ),
    ).toBeCloseTo(1, 15); // scale doesn't matter
    expect(cosine([0, 0], [1, 2])).toBeNaN();
    expect(() => cosine([1], [1, 2])).toThrow(/differ/);
  });

  it('mean-centring removes the shared direction', () => {
    const vs = [Float64Array.from([5, 1]), Float64Array.from([5, -1]), Float64Array.from([5, 0])];
    expect(cosine(vs[0] as Float64Array, vs[1] as Float64Array)).toBeGreaterThan(0.9); // dominated by the shared 5
    const c = meanCenter(vs);
    expect(Array.from(c[2] as Float64Array)).toEqual([0, 0]);
    expect(cosine(c[0] as Float64Array, c[1] as Float64Array)).toBeCloseTo(-1, 12);
  });
});

describe('representations', () => {
  it('flags words the tokenizer splits, and takes the mean of their embeddings', () => {
    const king = wordTokens(tokenizer, 'king');
    expect(king.multiToken).toBe(false);
    expect(Array.from(tokenEmbedding(model, king))).toEqual(
      Array.from(
        model.wte.data.subarray((king.ids[0] as number) * d, ((king.ids[0] as number) + 1) * d),
      ),
    );
    const odd = wordTokens(tokenizer, 'xylophone');
    expect(odd.multiToken).toBe(true);
    expect(odd.strings.join('')).toBe(' xylophone');
    const mean = tokenEmbedding(model, odd);
    const manual = Array.from(
      { length: d },
      (_, i) =>
        odd.ids.reduce((s, id) => s + (model.wte.data[id * d + i] as number), 0) / odd.ids.length,
    );
    Array.from(mean).forEach((v, i) => {
      expect(v).toBeCloseTo(manual[i] as number, 12);
    });
  });

  it('takes contextual and sentence representations from the recorded residual stream', () => {
    const sentence = 'the king saw a cat.';
    const king = wordTokens(tokenizer, 'king');
    const site = 'blocks.1.hook_resid_post';
    const store = record(model, tokenizer, [sentence], { sites: site });
    const ids = store.inputs[0]?.tokenIds as number[];
    const at = ids.indexOf(king.ids[0] as number);
    const r = store.get(site, 0);
    expect(Array.from(contextualRepresentation(model, tokenizer, sentence, king, site))).toEqual(
      Array.from(r.data.subarray(at * d, (at + 1) * d)),
    );
    const [sent] = sentenceRepresentations(model, tokenizer, sentence, [site]);
    for (let i = 0; i < d; i++) {
      const m = ids.reduce((s, _, p) => s + (r.data[p * d + i] as number), 0) / ids.length;
      expect(sent?.[i]).toBeCloseTo(m, 6);
    }
    expect(() =>
      contextualRepresentation(model, tokenizer, 'no such word here', king, site),
    ).toThrow(/not tokenized/);
  });

  it('finds nearest neighbours in the vocabulary by embedding cosine', () => {
    const id = wordTokens(tokenizer, 'queen').ids[0] as number;
    const nn = nearestNeighbours(model, id, 5);
    const row = (t: number) => model.wte.data.subarray(t * d, (t + 1) * d);
    const brute = Array.from({ length: tokenizer.vocabSize }, (_, t) => t)
      .filter((t) => t !== id)
      .map((t) => ({ id: t, cosine: cosine(row(id), row(t)) }))
      .sort((a, b) => b.cosine - a.cosine || a.id - b.id)
      .slice(0, 5);
    expect(nn).toEqual(brute);
  });
});

describe('layerSweep', () => {
  it('reports every pair at every layer against a random-pair baseline, raw and centred', () => {
    const sweep = layerSweep(model, tokenizer, {
      related: [
        ['king', 'queen'],
        ['dog', 'cat'],
      ],
      controls: [['king', 'cat']],
      baselineWords: ['the', 'and', 'saw', 'lord', 'is', 'happy', 'a'],
      contexts: ['the {w} is here.', 'I saw the {w}.'],
      randomPairs: 50,
    });
    expect(sweep.sites).toEqual(sweepSites(model));
    expect(sweep.sites).toEqual([
      'hook_embed',
      'blocks.0.hook_resid_post',
      'blocks.1.hook_resid_post',
    ]);
    expect(sweep.baseline).toHaveLength(3);
    expect(sweep.baseline.every((b) => b.n === 50 && b.p05 <= b.p50 && b.p50 <= b.p95)).toBe(true);
    expect(sweep.pairs.map((p) => [p.a, p.b, p.kind])).toEqual([
      ['king', 'queen', 'related'],
      ['dog', 'cat', 'related'],
      ['king', 'cat', 'control'],
    ]);
    for (const p of sweep.pairs) {
      for (const key of ['raw', 'centered', 'z', 'percentile'] as const)
        expect(p[key]).toHaveLength(3);
      p.raw.forEach((r, s) => {
        expect(p.z[s]).toBeCloseTo(
          (r - (sweep.baseline[s]?.mean as number)) / (sweep.baseline[s]?.sd as number),
          10,
        );
      });
    }
    expect(sweep.words.king?.multiToken).toBe(false);
    // Deterministic for a seed.
    expect(
      layerSweep(model, tokenizer, {
        related: [['king', 'queen']],
        controls: [],
        baselineWords: ['the', 'and', 'saw'],
        contexts: ['the {w} is here.'],
        randomPairs: 10,
      }).baseline,
    ).toEqual(
      layerSweep(model, tokenizer, {
        related: [['king', 'queen']],
        controls: [],
        baselineWords: ['the', 'and', 'saw'],
        contexts: ['the {w} is here.'],
        randomPairs: 10,
      }).baseline,
    );
  });
});
