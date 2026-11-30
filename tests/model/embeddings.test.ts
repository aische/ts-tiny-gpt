import { describe, expect, it } from 'vitest';
import { gradcheck } from '../../src/autograd/gradcheck';
import { backward } from '../../src/autograd/graph';
import { sum } from '../../src/autograd/ops';
import { embed } from '../../src/model/embeddings';
import { listHookPoints } from '../../src/nn/hooks';
import { normalInit } from '../../src/nn/init';
import { Module } from '../../src/nn/module';
import { type Tensor, zeros } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

/** The embedding part of a GPT: owns wte and wpe at the top level, as GPT will (D-6). */
class EmbedOnly extends Module {
  readonly wte: Tensor;
  readonly wpe: Tensor;
  constructor(V: number, nCtx: number, d: number) {
    super();
    const rng = new Rng('embed').fork('init');
    this.wte = this.registerParam('wte', normalInit([V, d], rng, 0.5, 'f64'), { decay: false });
    this.wpe = this.registerParam('wpe', normalInit([nCtx, d], rng, 0.5, 'f64'), { decay: false });
  }
  forward(ids: number[], B: number, T: number): Tensor {
    return embed(this, ids, B, T, (site, act) => this.hook(site, act));
  }
}

describe('embed', () => {
  const [V, nCtx, d] = [7, 5, 3];
  const ids = [3, 1, 3, 6, 0, 0]; // B = 2 sequences of T = 3, with repeated ids

  it('gives row (b, t) exactly wte[ids[b, t]] + wpe[t]', () => {
    const m = new EmbedOnly(V, nCtx, d);
    const x = m.forward(ids, 2, 3);
    expect(x.shape).toEqual([2, 3, d]);
    for (let b = 0; b < 2; b++)
      for (let t = 0; t < 3; t++)
        for (let j = 0; j < d; j++) {
          expect(x.get(b, t, j)).toBe(m.wte.get(ids[b * 3 + t] as number, j) + m.wpe.get(t, j));
        }
  });

  it('passes gradcheck through both tables, with repeated ids', () => {
    const m = new EmbedOnly(V, nCtx, d);
    gradcheck((wte, wpe) => embed({ wte, wpe }, ids, 2, 3), [m.wte, m.wpe]);
  });

  it('only sends gradient to the rows that were used', () => {
    const m = new EmbedOnly(V, nCtx, d);
    backward(sum(m.forward(ids, 2, 3)));
    const wteGrad = m.wte.grad as Tensor;
    const wpeGrad = m.wpe.grad as Tensor;
    // Token 3 appears twice, token 0 twice, tokens 1 and 6 once; ∂sum/∂row = count per element.
    expect(wteGrad.get(3, 0)).toBe(2);
    expect(wteGrad.get(1, 0)).toBe(1);
    expect(wteGrad.get(2, 0)).toBe(0);
    // Positions 0..2 are each used by both sequences; positions 3 and 4 not at all.
    expect(wpeGrad.get(0, 0)).toBe(2);
    expect(wpeGrad.get(4, 0)).toBe(0);
  });

  it('exposes hook_embed and hook_pos_embed, which can replace either part', () => {
    const m = new EmbedOnly(V, nCtx, d);
    expect(listHookPoints(m.hooks, () => m.forward(ids, 2, 3))).toEqual([
      { name: 'hook_embed', shape: [2, 3, d] },
      { name: 'hook_pos_embed', shape: [2, 3, d] },
    ]);
    const noPosition = m.hooks.scoped(
      [['hook_pos_embed', (act) => zeros(act.shape, act.dtype)]],
      () => m.forward(ids, 2, 3),
    );
    expect(noPosition.get(1, 2, 1)).toBe(m.wte.get(0, 1));
  });

  it('rejects sequences longer than the context, unknown ids and a wrong id count', () => {
    const m = new EmbedOnly(V, nCtx, d);
    expect(() => m.forward([1, 2, 3, 4, 5, 6], 1, 6)).toThrow(
      /sequence length 6 exceeds the context length 5/,
    );
    expect(() => m.forward([1, 7], 1, 2)).toThrow(/id 7 at position 1 is outside 0..6/);
    expect(() => m.forward([1, 2, 3], 2, 2)).toThrow(/got 3 token ids for B = 2, T = 2/);
  });
});
