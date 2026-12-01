import { describe, expect, it } from 'vitest';
import { distribution } from '../../src/inference/sampling';
import {
  ablateHeads,
  ablateNeurons,
  compareNextToken,
  generationDiff,
  lossDiff,
  meanLoss,
  rankAblations,
  siteMeans,
} from '../../src/interp/ablation';
import { allSites, record } from '../../src/interp/recorder';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';
import { evalBatches } from '../../src/training/batching';

const corpus = 'Now is the winter of our discontent made glorious summer by this sun of York. ';
const tokenizer = new Tokenizer(
  trainBpe(corpus.repeat(10), { vocabSize: 300, specialTokens: [END_OF_TEXT] }),
);
const model = new GPT(withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize), { seed: 'ablation' });
// Larger weights so ablations have visible effects.
for (const p of model.parameters())
  if (p.shape.length === 2) for (let i = 0; i < p.numel; i++) p.data[i] = (p.data[i] as number) * 8;
const { dFF, nHead, dModel, nCtx } = model.config;
const dHead = dModel / nHead;
const text = 'Now is the winter of our discontent';
const tokens = Uint16Array.from(tokenizer.encode(corpus.repeat(4)));

/** Record every site, optionally with hooks applied first. */
function recordAll(hooks: Parameters<typeof model.hooks.scoped>[0] = []) {
  return model.hooks.scoped(hooks, () => record(model, tokenizer, [text], { sites: () => true }));
}

describe('ablateNeurons', () => {
  it('zero-ablation sets exactly the chosen activations to 0 and changes nothing upstream', () => {
    const base = recordAll();
    const ablated = recordAll([ablateNeurons(1, [3, 17])]);
    const T = base.inputs[0]?.tokenIds.length as number;
    const post = ablated.get('blocks.1.mlp.hook_post', 0).data;
    const basePost = base.get('blocks.1.mlp.hook_post', 0).data;
    let zeroed = 0;
    for (let t = 0; t < T; t++) {
      for (let n = 0; n < dFF; n++) {
        if (n === 3 || n === 17) {
          expect(post[t * dFF + n]).toBe(0);
          zeroed++;
        } else {
          expect(post[t * dFF + n]).toBe(basePost[t * dFF + n]); // bit-identical
        }
      }
    }
    expect(zeroed).toBe(2 * T);
    // Everything computed before the ablation point is unchanged…
    const sites = allSites(model.config);
    for (const site of sites.slice(0, sites.indexOf('blocks.1.mlp.hook_post'))) {
      expect(Array.from(ablated.get(site, 0).data), site).toEqual(
        Array.from(base.get(site, 0).data),
      );
    }
    // …and the output does change.
    expect(Array.from(ablated.get('hook_logits', 0).data)).not.toEqual(
      Array.from(base.get('hook_logits', 0).data),
    );
  });

  it('mean and value modes set the chosen neurons to the given values', () => {
    const means = Float64Array.from({ length: dFF }, (_, n) => n / 100);
    const r = recordAll([ablateNeurons(0, [5], 'mean', { means })]);
    const v = recordAll([ablateNeurons(0, [5, 6], { value: 2.5 })]);
    const T = r.inputs[0]?.tokenIds.length as number;
    for (let t = 0; t < T; t++) {
      expect(r.get('blocks.0.mlp.hook_post', 0).data[t * dFF + 5]).toBeCloseTo(0.05, 6);
      expect(v.get('blocks.0.mlp.hook_post', 0).data[t * dFF + 6]).toBe(2.5);
    }
    expect(() => recordAll([ablateNeurons(0, [5], 'mean')])).toThrow(/needs mean activations/);
    expect(() => recordAll([ablateNeurons(0, [dFF])])).toThrow(/not in 0/);
  });
});

describe('ablateHeads', () => {
  it('zeroes exactly one head’s z and leaves the attention pattern and the other heads alone', () => {
    const base = recordAll();
    const ablated = recordAll([ablateHeads(1, [1])]);
    const T = base.inputs[0]?.tokenIds.length as number;
    const z = ablated.get('blocks.1.attn.hook_z', 0).data;
    const zBase = base.get('blocks.1.attn.hook_z', 0).data;
    for (let h = 0; h < nHead; h++) {
      for (let i = 0; i < T * dHead; i++) {
        expect(z[h * T * dHead + i]).toBe(h === 1 ? 0 : (zBase[h * T * dHead + i] as number));
      }
    }
    expect(Array.from(ablated.get('blocks.1.attn.hook_pattern', 0).data)).toEqual(
      Array.from(base.get('blocks.1.attn.hook_pattern', 0).data),
    );
    expect(Array.from(ablated.get('blocks.1.attn.hook_out', 0).data)).not.toEqual(
      Array.from(base.get('blocks.1.attn.hook_out', 0).data),
    );
  });
});

describe('comparing runs', () => {
  it('ablating nothing gives KL = 0 and identical generation', () => {
    for (const hooks of [[], [ablateNeurons(1, [])], [ablateHeads(0, [])]]) {
      const c = compareNextToken(model, tokenizer, text, hooks);
      expect(c.kl).toBe(0);
      expect(c.argmaxChanged).toBe(false);
      expect(c.biggestChanges.every((x) => x.base === x.ablated)).toBe(true);
      const g = generationDiff(model, tokenizer, text, hooks, {
        maxNewTokens: 30,
        temperature: 1,
        seed: 3,
        stopAtEot: false,
      });
      expect(g.identical).toBe(true);
      expect(g.base).toBe(g.ablated);
      expect(lossDiff(model, tokens, hooks, { seqLen: nCtx, maxBatches: 2 }).diff).toBe(0);
    }
  });

  it('quantifies the difference: KL, top changes, target ranks, loss and generation', () => {
    const hooks = [
      ablateNeurons(
        1,
        Array.from({ length: 32 }, (_, n) => n),
      ),
      ablateHeads(1, [0, 1]),
    ];
    const c = compareNextToken(model, tokenizer, text, hooks, { targets: [' of'], k: 5 });
    // Recompute independently: both distributions, the KL and the target's probability and rank.
    const ids = tokenizer.encode(text);
    const p = distribution(model.predictNext(ids));
    const q = distribution(model.hooks.scoped(hooks, () => model.predictNext(ids)));
    let kl = 0;
    p.forEach((pi, i) => {
      if (pi > 0) kl += pi * Math.log(pi / (q[i] as number));
    });
    expect(c.kl).toBeCloseTo(kl, 12);
    expect(c.kl).toBeGreaterThan(0);
    expect(c.baseTop).toHaveLength(5);
    const t = c.targets[0] as NonNullable<(typeof c.targets)[number]>;
    const of = tokenizer.encode(' of')[0] as number;
    expect(t).toMatchObject({ token: ' of', id: of, base: p[of], ablated: q[of] });
    expect(t.rankBase).toBe(1 + Array.from(p).filter((x) => x > (p[of] as number)).length);
    expect(t.rankAblated).toBe(1 + Array.from(q).filter((x) => x > (q[of] as number)).length);
    const top = c.biggestChanges[0] as { base: number; ablated: number };
    for (const x of c.biggestChanges)
      expect(Math.abs(x.ablated - x.base)).toBeLessThanOrEqual(
        Math.abs(top.ablated - top.base) + 1e-15,
      );
    const l = lossDiff(model, tokens, hooks, { seqLen: nCtx, maxBatches: 2 });
    expect(l.diff).not.toBe(0);
    expect(l.tokens).toBe(
      [...evalBatches(tokens, 8, nCtx, 2)].reduce((n, b) => n + b.batchSize * b.seqLen, 0),
    );
    const g = generationDiff(model, tokenizer, text, hooks, {
      maxNewTokens: 30,
      temperature: 1,
      seed: 3,
      stopAtEot: false,
    });
    expect(g.identical).toBe(false);
    expect(g.sameTokens).toBeLessThan(g.total);
    expect(() =>
      compareNextToken(model, tokenizer, text, hooks, { targets: [' winter of'] }),
    ).toThrow(/single token/);
  });

  it('computes the loss and the mean activations it ablates to from the same windows', () => {
    const batches = [...evalBatches(tokens, 8, nCtx, 2)];
    let sum = 0;
    let n = 0;
    for (const b of batches) {
      const { loss } = model.forward(b.inputs, { B: b.batchSize, T: b.seqLen, targets: b.targets });
      sum += (loss?.item() as number) * b.batchSize * b.seqLen;
      n += b.batchSize * b.seqLen;
    }
    expect(meanLoss(model, tokens, [], { seqLen: nCtx, maxBatches: 2 }).loss).toBeCloseTo(
      sum / n,
      10,
    );

    const means = siteMeans(model, tokens, 'blocks.0.mlp.hook_post', {
      seqLen: nCtx,
      maxBatches: 2,
    });
    expect(means).toHaveLength(dFF);
    const manual = new Float64Array(dFF);
    let count = 0;
    for (const b of batches) {
      model.hooks.scoped(
        [
          [
            'blocks.0.mlp.hook_post',
            (a) => {
              for (let r = 0; r < b.batchSize * b.seqLen; r++)
                for (let i = 0; i < dFF; i++)
                  manual[i] = (manual[i] as number) + (a.data[r * dFF + i] as number);
              count += b.batchSize * b.seqLen;
              return undefined;
            },
          ],
        ],
        () => model.forward(b.inputs, { B: b.batchSize, T: b.seqLen }),
      );
    }
    means.forEach((m, i) => {
      expect(m).toBeCloseTo((manual[i] as number) / count, 10);
    });
    expect(
      siteMeans(model, tokens, 'blocks.1.attn.hook_z', { seqLen: nCtx, maxBatches: 2 }),
    ).toHaveLength(nHead * dHead);
  });

  it('ranks candidate ablations by loss increase', () => {
    const ranked = rankAblations(
      model,
      tokens,
      [0, 1].flatMap((l) =>
        [0, 1].map((h) => ({ label: `L${l}H${h}`, hooks: [ablateHeads(l, [h])] })),
      ),
      { seqLen: nCtx, maxBatches: 1 },
    );
    expect(ranked).toHaveLength(4);
    for (let i = 1; i < ranked.length; i++)
      expect(ranked[i]?.lossIncrease).toBeLessThanOrEqual(ranked[i - 1]?.lossIncrease as number);
    const top = ranked[0] as { label: string; lossIncrease: number };
    const [, l, h] = /L(\d)H(\d)/.exec(top.label) as RegExpExecArray;
    expect(
      lossDiff(model, tokens, [ablateHeads(Number(l), [Number(h)])], {
        seqLen: nCtx,
        maxBatches: 1,
      }).diff,
    ).toBeCloseTo(top.lossIncrease, 10);
  });
});
