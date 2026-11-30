import { describe, expect, it } from 'vitest';
import { gradcheck } from '../../src/autograd/gradcheck';
import { backward } from '../../src/autograd/graph';
import { mul, sum } from '../../src/autograd/ops';
import { CausalSelfAttention } from '../../src/model/attention';
import { listHookPoints } from '../../src/nn/hooks';
import { Module } from '../../src/nn/module';
import { fromArray, randn, type Tensor } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

/** Registers the attention module as "attn", like a Transformer block does. */
class Wrapper extends Module {
  readonly attn: CausalSelfAttention;
  constructor(C: number, H: number, seed = 'attn') {
    super();
    const rng = new Rng(seed).fork('init');
    this.attn = this.registerModule(
      'attn',
      new CausalSelfAttention(C, H, rng, { layer: 0, dtype: 'f64' }),
    );
    // Larger weights than GPT-2's 0.02, so attention patterns aren't nearly uniform in tests.
    for (const p of this.parameters())
      for (let i = 0; i < p.numel; i++) p.data[i] = (p.data[i] as number) * 20 + 0.01 * i;
  }
}

const [B, T, C, H] = [2, 5, 8, 2];
const D = C / H;
const input = (seed = 'x') => randn([B, T, C], new Rng(seed), { dtype: 'f64' });

/** Plain-loop attention: projections, per-head causal softmax, weighted sum, output projection. */
function reference(
  m: CausalSelfAttention,
  x: Tensor,
  options: { zeroHead?: number; uniform?: boolean } = {},
) {
  const at = (t: Tensor, ...i: number[]) => t.get(...i);
  const qkv = (b: number, t: number, j: number) => {
    let s = at(m.b_qkv, j);
    for (let c = 0; c < C; c++) s += at(x, b, t, c) * at(m.w_qkv, c, j);
    return s;
  };
  const out: number[] = [];
  for (let b = 0; b < B; b++)
    for (let t = 0; t < T; t++) {
      const z = new Array<number>(C).fill(0); // concatenated head outputs
      for (let h = 0; h < H; h++) {
        if (h === options.zeroHead) continue;
        const scores: number[] = [];
        for (let s = 0; s <= t; s++) {
          let dot = 0;
          for (let d = 0; d < D; d++) dot += qkv(b, t, h * D + d) * qkv(b, s, C + h * D + d);
          scores.push(dot / Math.sqrt(D));
        }
        const m0 = Math.max(...scores);
        const e = scores.map((v) => (options.uniform ? 1 : Math.exp(v - m0)));
        const total = e.reduce((a, v) => a + v, 0);
        for (let s = 0; s <= t; s++)
          for (let d = 0; d < D; d++)
            z[h * D + d] =
              (z[h * D + d] as number) + ((e[s] as number) / total) * qkv(b, s, 2 * C + h * D + d);
      }
      for (let j = 0; j < C; j++) {
        let o = at(m.b_o, j);
        for (let c = 0; c < C; c++) o += (z[c] as number) * at(m.w_o, c, j);
        out.push(o);
      }
    }
  return out;
}

function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>, tol = 1e-11) {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i] as number;
    const e = expected[i] as number;
    if (Math.abs(a - e) > tol * Math.max(1, Math.abs(e)))
      throw new Error(`index ${i}: got ${a}, expected ${e}`);
  }
}

/** A causal pattern that spreads attention evenly over positions 0..i. */
function uniformCausal(shape: readonly number[]): Tensor {
  const P = fromArray(new Float64Array(B * H * T * T), shape, 'f64');
  for (let bh = 0; bh < B * H; bh++)
    for (let i = 0; i < T; i++)
      for (let j = 0; j <= i; j++) P.data[(bh * T + i) * T + j] = 1 / (i + 1);
  return P;
}

describe('CausalSelfAttention', () => {
  it('matches a plain-loop reference and keeps the shape [B, T, C]', () => {
    const { attn } = new Wrapper(C, H);
    const x = input();
    const out = attn.forward(x);
    expect(out.shape).toEqual([B, T, C]);
    expectClose(out.data, reference(attn, x));
  });

  it('produces causal attention patterns whose rows sum to 1', () => {
    const w = new Wrapper(C, H);
    let P: Tensor | undefined;
    w.hooks.add('attn.hook_pattern', (p) => {
      P = p;
    });
    w.attn.forward(input());
    expect(P?.shape).toEqual([B, H, T, T]);
    for (let bh = 0; bh < B * H; bh++)
      for (let i = 0; i < T; i++) {
        let rowSum = 0;
        for (let j = 0; j < T; j++) {
          const p = P?.data[(bh * T + i) * T + j] as number;
          if (j > i) expect(p).toBe(0);
          rowSum += p;
        }
        expect(rowSum).toBeCloseTo(1, 14);
      }
  });

  it('passes gradcheck for the input and all four parameters (d = 8, H = 2, T = 5)', () => {
    const { attn } = new Wrapper(C, H);
    gradcheck((x) => attn.forward(x), [input()]);
    // The parameters are read by the module itself; gradcheck perturbs them in place.
    gradcheck(() => attn.forward(input('fixed')), attn.parameters());
  });

  it('lists its hook sites with the documented shapes', () => {
    const w = new Wrapper(C, H);
    expect(
      listHookPoints(w.hooks, () => w.attn.forward(input())).map((p) => [p.name, p.shape]),
    ).toEqual([
      ['attn.hook_q', [B, H, T, D]],
      ['attn.hook_k', [B, H, T, D]],
      ['attn.hook_v', [B, H, T, D]],
      ['attn.hook_pattern', [B, H, T, T]],
      ['attn.hook_z', [B, H, T, D]],
      ['attn.hook_out', [B, T, C]],
    ]);
  });

  it('zeroing head h at hook_z equals removing that head by hand', () => {
    const w = new Wrapper(C, H);
    const x = input();
    for (let h = 0; h < H; h++) {
      const mask = fromArray(new Float64Array(B * H * T * D).fill(1), [B, H, T, D], 'f64');
      for (let b = 0; b < B; b++) mask.data.fill(0, (b * H + h) * T * D, (b * H + h + 1) * T * D);
      const out = w.hooks.scoped([['attn.hook_z', (z) => mul(z, mask)]], () => w.attn.forward(x));
      expectClose(out.data, reference(w.attn, x, { zeroHead: h }));
    }
  });

  it('a constant replacement pattern changes the output and cuts gradients to q and k', () => {
    const w = new Wrapper(C, H);
    const x = input();
    const out = w.hooks.scoped([['attn.hook_pattern', (p) => uniformCausal(p.shape)]], () =>
      w.attn.forward(x),
    );
    expectClose(out.data, reference(w.attn, x, { uniform: true }));

    backward(sum(out));
    const g = w.attn.w_qkv.grad as Tensor;
    let qk = 0;
    let vMax = 0;
    for (let r = 0; r < C; r++)
      for (let c = 0; c < 3 * C; c++) {
        const val = Math.abs(g.get(r, c));
        if (c < 2 * C) qk = Math.max(qk, val);
        else vMax = Math.max(vMax, val);
      }
    expect(qk).toBe(0); // the q and k columns of w_qkv received no gradient
    expect(vMax).toBeGreaterThan(0); // the v columns did
  });

  it('a replacement computed from the pattern keeps exact gradients (gradcheck with the hook active)', () => {
    const w = new Wrapper(C, H);
    // Damp attention to position 0 by half: still computed from P, so gradients flow through it.
    const damp = fromArray(new Float64Array(B * H * T * T).fill(1), [B, H, T, T], 'f64');
    for (let r = 0; r < B * H * T; r++) damp.data[r * T] = 0.5;
    w.hooks.add('attn.hook_pattern', (p) => mul(p, damp));
    gradcheck(() => w.attn.forward(input('fixed')), w.parameters());
  });

  it('rejects a model width that does not split into the heads', () => {
    expect(() => new CausalSelfAttention(10, 3, new Rng(1))).toThrow(/not divisible by 3 heads/);
  });
});
