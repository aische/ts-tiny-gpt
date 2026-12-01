import { describe, expect, it } from 'vitest';
import { attentionFrom, headSummaries, patternMatrix } from '../../src/interp/attention';
import { type ActivationRecord, record } from '../../src/interp/recorder';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { Tokenizer } from '../../src/tokenizer/tokenizer';

const tokenizer = new Tokenizer(
  trainBpe('Friends, Romans, countrymen, lend me your ears; '.repeat(6), { vocabSize: 280 }),
);
const config = withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize);
const model = new GPT(config, { seed: 'attention' });
const { nCtx, nHead, nLayer } = config;

/** Text of exactly nCtx tokens (the longest prompt the model accepts). */
function fullContext(): string {
  let text = '';
  while (tokenizer.encode(`${text}x`).length <= nCtx) text += 'x';
  expect(tokenizer.encode(text)).toHaveLength(nCtx);
  return text;
}

describe('attention views', () => {
  it('show exactly hook_pattern for every layer and head, at the full context length, with the future masked', () => {
    const text = fullContext();
    const ids = tokenizer.encode(text);
    const captured = new Map<string, Float32Array | Float64Array>();
    model.hooks.scoped(
      [
        [
          /hook_pattern$/,
          (p, ctx) => {
            captured.set(ctx.name, p.data.slice());
            return undefined;
          },
        ],
      ],
      () => model.forward(ids, { B: 1, T: ids.length }),
    );
    const store = record(model, tokenizer, [text], { sites: /hook_pattern$/ });
    for (let l = 0; l < nLayer; l++) {
      const r = store.get(`blocks.${l}.attn.hook_pattern`, 0);
      const full = captured.get(`blocks.${l}.attn.hook_pattern`) as Float32Array; // [1, H, T, T]
      for (let h = 0; h < nHead; h++) {
        const m = patternMatrix(r, h);
        expect(m).toMatchObject({ layer: l, head: h, T: nCtx });
        expect(Array.from(m.values)).toEqual(
          Array.from(full.subarray(h * nCtx * nCtx, (h + 1) * nCtx * nCtx)),
        );
        for (let q = 0; q < nCtx; q++) {
          let rowSum = 0;
          for (let k = 0; k < nCtx; k++) {
            const v = m.values[q * nCtx + k] as number;
            expect(m.masked(q, k)).toBe(k > q);
            if (m.masked(q, k)) expect(v).toBe(0); // upper triangle: nothing to draw
            rowSum += v;
          }
          expect(rowSum).toBeCloseTo(1, 5);
        }
      }
    }
  });

  it('gives one token’s attention row in every layer and head', () => {
    const store = record(model, tokenizer, ['Friends, Romans, countrymen'], {
      sites: /hook_pattern$/,
    });
    const records = store.records;
    const rows = attentionFrom(records, 4);
    expect(rows).toHaveLength(nLayer * nHead);
    for (const { layer, head, weights } of rows) {
      const m = patternMatrix(store.get(`blocks.${layer}.attn.hook_pattern`, 0), head);
      expect(weights).toEqual(Array.from(m.values.subarray(4 * m.T, 4 * m.T + 5)));
    }
    expect(() => attentionFrom(records, 99)).toThrow(/query 99/);
  });

  it('summarizes heads: a previous-token head and a uniform head', () => {
    const T = 6;
    const data = new Float32Array(2 * T * T);
    for (let q = 0; q < T; q++) {
      data[q * T + Math.max(0, q - 1)] = 1; // head 0: previous token (position 0 attends to itself)
      for (let k = 0; k <= q; k++) data[T * T + q * T + k] = 1 / (q + 1); // head 1: uniform
    }
    const r: ActivationRecord = {
      site: 'blocks.2.attn.hook_pattern',
      layer: 2,
      inputIndex: 0,
      axes: ['head', 'position', 'key'],
      shape: [2, T, T],
      positions: [0, 1, 2, 3, 4, 5],
      heads: [0, 1],
      data,
    };
    const [prev, uniform] = headSummaries([r]);
    expect(prev).toMatchObject({ layer: 2, head: 0, previous: 1, self: 0, entropy: 0, rows: 5 });
    expect(prev?.first).toBeCloseTo(1 / 5, 6); // only query 1's previous token is the first
    const mean = (f: (q: number) => number) => [1, 2, 3, 4, 5].reduce((s, q) => s + f(q), 0) / 5;
    expect(uniform?.previous).toBeCloseTo(
      mean((q) => 1 / (q + 1)),
      6,
    );
    expect(uniform?.first).toBeCloseTo(
      mean((q) => 1 / (q + 1)),
      6,
    );
    expect(uniform?.entropy).toBeCloseTo(1, 6);
  });

  it('needs pattern records with every position', () => {
    const partial = record(model, tokenizer, ['Friends, Romans'], {
      sites: /hook_pattern$/,
      positions: 'last',
    });
    expect(() => patternMatrix(partial.records[0] as ActivationRecord, 0)).toThrow(/all positions/);
    const other = record(model, tokenizer, ['Friends'], { sites: 'hook_embed' });
    expect(() => headSummaries(other.records)).toThrow(/not an attention pattern/);
  });
});
