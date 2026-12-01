import { describe, expect, it } from 'vitest';
import { distribution } from '../../src/inference/sampling';
import { generationDiff } from '../../src/interp/ablation';
import { allSites, record } from '../../src/interp/recorder';
import {
  decodeDirection,
  encodeDirection,
  meanDifferenceDirection,
  nextTokenMass,
  randomDirection,
  steer,
} from '../../src/interp/steering';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';

const corpus = 'my love is sweet and fair. the war is cruel and bloody. ';
const tokenizer = new Tokenizer(
  trainBpe(corpus.repeat(12), { vocabSize: 300, specialTokens: [END_OF_TEXT] }),
);
const model = new GPT(withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize), { seed: 'steering' });
const d = model.config.dModel;
const love = ['my love is sweet', 'sweet and fair love', 'fair is my love'];
const war = ['the war is cruel', 'cruel and bloody war', 'bloody is the war'];
const site = 'blocks.1.hook_resid_mid';
const text = 'my love is cruel and';

const recordAll = (hooks: Parameters<typeof model.hooks.scoped>[0] = []) =>
  model.hooks.scoped(hooks, () => record(model, tokenizer, [text], { sites: () => true }));

describe('steering', () => {
  const direction = meanDifferenceDirection(model, tokenizer, site, love, war, {
    label: 'love − war',
  });

  it('changes only the chosen site: everything before it is identical, the site gets + scale × direction', () => {
    const base = recordAll();
    const steered = recordAll([steer(direction, 1.5)]);
    const sites = allSites(model.config);
    for (const s of sites.slice(0, sites.indexOf(site))) {
      expect(Array.from(steered.get(s, 0).data), s).toEqual(Array.from(base.get(s, 0).data));
    }
    const before = base.get(site, 0).data;
    const after = steered.get(site, 0).data;
    for (let i = 0; i < before.length; i++) {
      expect(after[i]).toBe(
        Math.fround((before[i] as number) + 1.5 * (direction.vector[i % d] as number)),
      );
    }
    expect(Array.from(steered.get('hook_logits', 0).data)).not.toEqual(
      Array.from(base.get('hook_logits', 0).data),
    );
  });

  it('scale 0 equals no steering: same logits, same generation, same target mass', () => {
    const base = recordAll();
    const zero = recordAll([steer(direction, 0)]);
    for (const s of allSites(model.config))
      expect(Array.from(zero.get(s, 0).data), s).toEqual(Array.from(base.get(s, 0).data));
    const g = generationDiff(model, tokenizer, text, [steer(direction, 0)], {
      maxNewTokens: 25,
      seed: 2,
      stopAtEot: false,
    });
    expect(g.identical).toBe(true);
    expect(nextTokenMass(model, tokenizer, [text], [' love'], [steer(direction, 0)])).toBe(
      nextTokenMass(model, tokenizer, [text], [' love']),
    );
  });

  it('can steer only from a position on (e.g. after the prompt)', () => {
    const base = recordAll();
    const steered = recordAll([steer(direction, 3, { from: 2 })]);
    const T = base.inputs[0]?.tokenIds.length as number;
    const before = base.get(site, 0).data;
    const after = steered.get(site, 0).data;
    for (let t = 0; t < T; t++) {
      const same = Array.from(after.subarray(t * d, (t + 1) * d)).every(
        (v, i) => v === before[t * d + i],
      );
      expect(same, `position ${t}`).toBe(t < 2);
    }
  });

  it('builds the mean-difference direction from the recorded activations', () => {
    const mean = (texts: string[], position: 'mean' | 'last') => {
      const store = record(model, tokenizer, texts, {
        sites: site,
        positions: position === 'last' ? 'last' : 'all',
      });
      const m = new Float64Array(d);
      texts.forEach((_, i) => {
        const r = store.get(site, i);
        const rows = r.positions.length;
        for (let p = 0; p < rows; p++)
          for (let j = 0; j < d; j++)
            m[j] = (m[j] as number) + (r.data[p * d + j] as number) / rows / texts.length;
      });
      return m;
    };
    for (const position of ['mean', 'last'] as const) {
      const dir = meanDifferenceDirection(model, tokenizer, site, love, war, { position });
      const a = mean(love, position);
      const b = mean(war, position);
      dir.vector.forEach((v, j) => {
        expect(v).toBeCloseTo((a[j] as number) - (b[j] as number), 12);
      });
      expect(dir.norm).toBeCloseTo(Math.hypot(...dir.vector), 12);
      expect(dir).toMatchObject({ nA: 3, nB: 3, position, site });
      expect(dir.activationNorm).toBeGreaterThan(0);
    }
  });

  it('provides a random control direction with the same norm', () => {
    const r1 = randomDirection(direction);
    expect(Math.hypot(...r1.vector)).toBeCloseTo(direction.norm, 10);
    expect(Array.from(randomDirection(direction).vector)).toEqual(Array.from(r1.vector));
    expect(Array.from(randomDirection(direction, 'other').vector)).not.toEqual(
      Array.from(r1.vector),
    );
    expect(r1.label).toContain('random');
  });

  it('measures the probability of target tokens and saves directions', () => {
    const p = distribution(model.predictNext(tokenizer.encode(text)));
    const ids = [' love', ' war'].map((t) => tokenizer.encode(t)[0] as number);
    expect(nextTokenMass(model, tokenizer, [text], [' love', ' war'])).toBeCloseTo(
      (p[ids[0] as number] as number) + (p[ids[1] as number] as number),
      12,
    );
    const loaded = decodeDirection(encodeDirection(direction));
    expect(Array.from(loaded.vector)).toEqual(Array.from(direction.vector));
    expect(loaded).toMatchObject({ site, norm: direction.norm, label: 'love − war', nA: 3 });
  });

  it('rejects sites and directions it cannot steer with', () => {
    expect(() =>
      meanDifferenceDirection(model, tokenizer, 'blocks.0.attn.hook_q', love, war),
    ).toThrow(/d_model/);
    expect(() => steer({ ...direction, site: 'blocks.0.mlp.hook_post' }, 1)).toThrow(/d_model/);
    expect(() => recordAll([steer({ ...direction, vector: new Float64Array(3) }, 1)])).toThrow(
      /3 dims/,
    );
    expect(() => nextTokenMass(model, tokenizer, [text], [' love is'])).toThrow(/single tokens/);
  });
});
