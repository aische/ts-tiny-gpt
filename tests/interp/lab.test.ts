import { describe, expect, it } from 'vitest';
import { diffResults, toJson } from '../../src/interp/experiment';
import {
  type AblationProbeConfig,
  ablationProbe,
  type SimilarityProbeConfig,
  type SteeringProbeConfig,
  similarityProbe,
  steeringProbe,
} from '../../src/interp/lab';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';

const corpus =
  'the king and the queen. my love is sweet. the war is cruel. the day and the night. ';
const tokenizer = new Tokenizer(
  trainBpe(corpus.repeat(12), { vocabSize: 300, specialTokens: [END_OF_TEXT] }),
);
const model = new GPT(withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize), { seed: 'lab' });
const tokens = Uint16Array.from(tokenizer.encode(corpus.repeat(8)));
const generation = { maxNewTokens: 8, temperature: 0.8, topK: 20, seed: 3 };

/** Results survive the trip through JSON unchanged (the record and the UI read them from there). */
const roundTrips = (value: unknown) =>
  expect(diffResults(JSON.parse(toJson(value)), value)).toEqual([]);

describe('Experiment Lab probes', () => {
  const ablation: AblationProbeConfig = {
    prompt: 'the king and',
    layer: 1,
    component: 'neurons',
    indices: [0, 5],
    mode: 'mean',
    targets: [' the'],
    generation,
    meanBatches: 1,
  };

  it('ablation: deterministic, reports targets and generations, and survives JSON', () => {
    const a = ablationProbe(model, tokenizer, tokens, ablation);
    const b = ablationProbe(model, tokenizer, tokens, ablation);
    expect(b).toEqual(a);
    expect(a.site).toBe('blocks.1.mlp.hook_post');
    expect(a.comparison.targets.map((t) => t.token)).toEqual([' the']);
    expect(a.comparison.kl).toBeGreaterThanOrEqual(0);
    expect(a.generation.total).toBeGreaterThan(0);
    roundTrips(a);

    const heads = ablationProbe(model, tokenizer, tokens, {
      ...ablation,
      component: 'heads',
      indices: [1],
      mode: 'zero',
    });
    expect(heads.site).toBe('blocks.1.attn.hook_z');
    expect(heads.comparison.kl).toBeGreaterThan(0);
  });

  const steering: SteeringProbeConfig = {
    layer: 0,
    groupA: ['my love is sweet', 'sweet love'],
    groupB: ['the war is cruel', 'cruel war'],
    scale: 4,
    prompt: 'the',
    generation,
    controlSeed: 'control',
  };

  it('steering: scale 0 changes nothing; a non-zero scale changes the prediction', () => {
    const zero = steeringProbe(model, tokenizer, { ...steering, scale: 0 });
    expect(zero.next.steered).toEqual(zero.next.base);
    expect(zero.next.control).toEqual(zero.next.base);
    expect(zero.generation.steered).toBe(zero.generation.base);
    expect(zero.relativePush).toBe(0);

    const r = steeringProbe(model, tokenizer, steering);
    expect(r.site).toBe('blocks.0.hook_resid_post');
    expect(r.next.steered).not.toEqual(r.next.base);
    expect(r.next.base).toEqual(zero.next.base);
    expect(r.relativePush).toBeCloseTo((4 * r.norm) / r.activationNorm, 12);
    roundTrips(r);
  });

  it('similarity: every pair at every site, baseline words exclude the pair words', () => {
    const config: SimilarityProbeConfig = {
      pairs: [
        ['king', 'queen'],
        ['day', 'night'],
      ],
      contexts: ['the {w}.', 'my {w} is'],
      baselineWordCount: 6,
      randomPairs: 10,
      seed: 's',
      neighbours: ['king', 'zzzzqq'],
    };
    const r = similarityProbe(model, tokenizer, tokens, config);
    expect(r.sites).toHaveLength(model.config.nLayer + 1);
    expect(r.pairs.map((p) => `${p.a}/${p.b}`)).toEqual(['king/queen', 'day/night']);
    for (const p of r.pairs) expect(p.z).toHaveLength(r.sites.length);
    expect(Object.keys(r.words).sort()).toEqual(['day', 'king', 'night', 'queen']);
    expect(r.neighbours[0]?.neighbours.length).toBe(10);
    expect(r.neighbours[1]?.multiToken).toBe(true);
    expect(similarityProbe(model, tokenizer, tokens, config)).toEqual(r);
    expect(() => similarityProbe(model, tokenizer, tokenizer.encode('the king'), config)).toThrow(
      /only 0 frequent single-token words/,
    );
    roundTrips(r);
  });
});
