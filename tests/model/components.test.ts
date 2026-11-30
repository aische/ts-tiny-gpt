/**
 * Component tests across stacked blocks (spec §13 "Model tests"), run on the
 * full GPT model: embeddings → blocks → final LayerNorm → tied output head.
 */
import { describe, expect, it } from 'vitest';
import { backward } from '../../src/autograd/graph';
import { sum } from '../../src/autograd/ops';
import { DEFAULT_CONFIG, type ModelConfig, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { listHookPoints } from '../../src/nn/hooks';
import type { Tensor } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

const MINI: ModelConfig = { vocabSize: 50, nCtx: 16, dModel: 16, nHead: 4, dFF: 64, nLayer: 2 };
const randomIds = (n: number, V: number, seed: string) => {
  const rng = new Rng(seed);
  return Array.from({ length: n }, () => rng.int(V));
};
/** Values of position t (the whole last dimension) of sequence b. */
const row = (x: Tensor, b: number, t: number) => {
  const [, T, d] = x.shape as [number, number, number];
  return Array.from(x.data.slice((b * T + t) * d, (b * T + t + 1) * d));
};

describe('causality', () => {
  const model = new GPT(MINI);
  const T = 10;
  const ids = randomIds(T, MINI.vocabSize, 'causal');
  const base = model.logits(ids, 1, T);

  it('changing the token at position j leaves every earlier position bit-identical', () => {
    for (const j of [0, 3, T - 1]) {
      const changed = [...ids];
      changed[j] = ((changed[j] as number) + 1) % MINI.vocabSize;
      const out = model.logits(changed, 1, T);
      for (let t = 0; t < j; t++) expect(row(out, 0, t)).toEqual(row(base, 0, t));
      expect(row(out, 0, j)).not.toEqual(row(base, 0, j));
    }
  });

  it('a large change to position j’s residual stream does not reach earlier positions', () => {
    const j = 5;
    const out = model.hooks.scoped(
      [
        [
          'blocks.0.hook_resid_pre',
          (x) => {
            const y = x.clone();
            for (let c = 0; c < MINI.dModel; c++)
              y.data[j * MINI.dModel + c] = 1000 * ((c % 3) - 1);
            return y;
          },
        ],
      ],
      () => model.logits(ids, 1, T),
    );
    for (let t = 0; t < j; t++) expect(row(out, 0, t)).toEqual(row(base, 0, t));
    expect(row(out, 0, j)).not.toEqual(row(base, 0, j));
  });
});

describe('attention patterns in every layer and head', () => {
  it('are causal and their rows sum to 1', () => {
    const model = new GPT(MINI);
    const patterns: Tensor[] = [];
    model.hooks.add(/hook_pattern$/, (p) => {
      patterns.push(p);
    });
    const [B, T] = [3, 7];
    model.logits(randomIds(B * T, MINI.vocabSize, 'patterns'), B, T);
    expect(patterns).toHaveLength(MINI.nLayer);
    for (const P of patterns)
      for (let r = 0; r < B * MINI.nHead * T; r++) {
        const i = r % T;
        const values = Array.from(P.data.slice(r * T, (r + 1) * T));
        expect(values.slice(i + 1).every((v) => v === 0)).toBe(true);
        expect(values.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 6);
      }
  });
});

describe('shapes', () => {
  it('outputs logits [B, T, V] for B ∈ {1, 3} and T ∈ {1, 7, n_ctx}', () => {
    const model = new GPT(MINI);
    for (const B of [1, 3])
      for (const T of [1, 7, MINI.nCtx]) {
        expect(model.logits(randomIds(B * T, MINI.vocabSize, `s${B}${T}`), B, T).shape).toEqual([
          B,
          T,
          MINI.vocabSize,
        ]);
      }
  });

  it('rejects sequences longer than the context', () => {
    const model = new GPT(MINI);
    expect(() => model.logits(randomIds(MINI.nCtx + 1, 50, 'long'), 1, MINI.nCtx + 1)).toThrow(
      /exceeds the context/,
    );
  });
});

describe('batch independence', () => {
  it('a batch of 3 gives exactly the results of running each sequence alone', () => {
    const model = new GPT(MINI);
    const T = 9;
    const seqs = [0, 1, 2].map((s) => randomIds(T, MINI.vocabSize, `seq${s}`));
    const batched = model.logits(seqs.flat(), 3, T);
    seqs.forEach((ids, b) => {
      const alone = model.logits(ids, 1, T);
      for (let t = 0; t < T; t++) expect(row(batched, b, t)).toEqual(row(alone, 0, t));
    });
  });
});

describe('hook sites', () => {
  it('every D-6 site fires exactly once per forward pass, with its documented shape', () => {
    const model = new GPT(MINI);
    const [B, T] = [2, 6];
    const { dModel: d, nHead: H, dFF } = MINI;
    const D = d / H;
    const points = listHookPoints(model.hooks, () =>
      model.logits(randomIds(B * T, MINI.vocabSize, 'hooks'), B, T),
    );

    const expected: [string, number[]][] = [
      ['hook_embed', [B, T, d]],
      ['hook_pos_embed', [B, T, d]],
    ];
    for (let l = 0; l < MINI.nLayer; l++) {
      const p = `blocks.${l}`;
      expected.push(
        [`${p}.hook_resid_pre`, [B, T, d]],
        [`${p}.attn.hook_q`, [B, H, T, D]],
        [`${p}.attn.hook_k`, [B, H, T, D]],
        [`${p}.attn.hook_v`, [B, H, T, D]],
        [`${p}.attn.hook_pattern`, [B, H, T, T]],
        [`${p}.attn.hook_z`, [B, H, T, D]],
        [`${p}.attn.hook_out`, [B, T, d]],
        [`${p}.hook_resid_mid`, [B, T, d]],
        [`${p}.mlp.hook_pre`, [B, T, dFF]],
        [`${p}.mlp.hook_post`, [B, T, dFF]],
        [`${p}.mlp.hook_out`, [B, T, d]],
        [`${p}.hook_resid_post`, [B, T, d]],
      );
    }
    expected.push(['ln_f.hook_normalized', [B, T, d]], ['hook_logits', [B, T, MINI.vocabSize]]);
    expect(points.map((p) => [p.name, p.shape])).toEqual(expected);
    expect(new Set(points.map((p) => p.name)).size).toBe(points.length);
  });
});

describe('the spec configuration', () => {
  it('gives finite outputs and finite gradients for every parameter from a random init', () => {
    const model = new GPT(withVocab(DEFAULT_CONFIG, 4000));
    const out = model.logits(randomIds(128, 4000, 'spec'), 1, 128);
    expect(out.data.every(Number.isFinite)).toBe(true);
    backward(sum(out));
    for (const [name, p] of model.namedParameters()) {
      if (!p.grad?.data.every(Number.isFinite)) throw new Error(`non-finite gradient in ${name}`);
    }
    // 4,000·128 + 128·128 + 4·198,272 + 256; the tied head adds no parameters.
    expect(model.paramCount()).toBe(512_000 + 16_384 + 4 * 198_272 + 256);
  });
});
