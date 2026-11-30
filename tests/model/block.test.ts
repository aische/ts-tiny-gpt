import { describe, expect, it } from 'vitest';
import { layerNorm } from '../../src/autograd/fused';
import { gradcheck } from '../../src/autograd/gradcheck';
import { backward } from '../../src/autograd/graph';
import { gelu, sum } from '../../src/autograd/ops';
import { type BlockConfig, TransformerBlock } from '../../src/model/block';
import { LayerNorm } from '../../src/model/layernorm';
import { MLP } from '../../src/model/mlp';
import { listHookPoints } from '../../src/nn/hooks';
import { defaultParamGroups, Module, ModuleList } from '../../src/nn/module';
import { randn, type Tensor, zeros } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

/** Registers blocks under "blocks", exactly as the GPT model does. */
class Blocks extends Module {
  readonly blocks: ModuleList<TransformerBlock>;
  constructor(config: BlockConfig, n = 1, seed = 'block') {
    super();
    const rng = new Rng(seed).fork('init');
    this.blocks = this.registerModule(
      'blocks',
      new ModuleList(Array.from({ length: n }, (_, l) => new TransformerBlock(l, config, rng))),
    );
  }
  get first(): TransformerBlock {
    return this.blocks.items[0] as TransformerBlock;
  }
}

const SPEC: BlockConfig = { dModel: 128, nHead: 4, dFF: 512, nLayer: 4 };
const TINY: BlockConfig = { dModel: 8, nHead: 2, dFF: 16, nLayer: 2, dtype: 'f64' };

describe('TransformerBlock at the spec size', () => {
  const model = new Blocks(SPEC);

  it('has exactly the parameter names and shapes of D-6', () => {
    expect([...model.namedParameters()].map(([name, t]) => [name, t.shape])).toEqual([
      ['blocks.0.ln1.g', [128]],
      ['blocks.0.ln1.b', [128]],
      ['blocks.0.attn.w_qkv', [128, 384]],
      ['blocks.0.attn.b_qkv', [384]],
      ['blocks.0.attn.w_o', [128, 128]],
      ['blocks.0.attn.b_o', [128]],
      ['blocks.0.ln2.g', [128]],
      ['blocks.0.ln2.b', [128]],
      ['blocks.0.mlp.w_in', [128, 512]],
      ['blocks.0.mlp.b_in', [512]],
      ['blocks.0.mlp.w_out', [512, 128]],
      ['blocks.0.mlp.b_out', [128]],
    ]);
    expect(model.first.ln1.g.name).toBe('blocks.0.ln1.g');
  });

  it('has 198,272 parameters, as in the D-10 breakdown', () => {
    expect(model.first.paramCount()).toBe(198_272);
  });

  it('decays the four weight matrices only', () => {
    const [decay] = defaultParamGroups(model, 0.1);
    expect(decay?.params.map((t) => t.name)).toEqual([
      'blocks.0.attn.w_qkv',
      'blocks.0.attn.w_o',
      'blocks.0.mlp.w_in',
      'blocks.0.mlp.w_out',
    ]);
  });

  it('produces finite outputs and gradients from a random initialization', () => {
    const x = randn([1, 128, 128], new Rng('x'), { requiresGrad: true });
    const y = model.first.forward(x);
    expect(y.shape).toEqual([1, 128, 128]);
    expect(y.data.every(Number.isFinite)).toBe(true);
    backward(sum(y));
    expect(x.grad?.data.every(Number.isFinite)).toBe(true);
    for (const p of model.parameters()) expect(p.grad?.data.every(Number.isFinite)).toBe(true);
  });

  it('initializes the residual projections smaller than the others (D-10)', () => {
    const std = (t: Tensor) =>
      Math.sqrt(Array.from(t.data).reduce((s, v) => s + v * v, 0) / t.numel);
    expect(std(model.first.attn.w_qkv)).toBeCloseTo(0.02, 3);
    expect(std(model.first.mlp.w_out)).toBeCloseTo(0.02 / Math.sqrt(8), 3);
  });
});

describe('TransformerBlock at tiny size (f64)', () => {
  const x = () => randn([2, 4, 8], new Rng('tiny-x'), { dtype: 'f64' });

  it('passes gradcheck for the input and all 12 parameters', () => {
    const { first } = new Blocks(TINY);
    gradcheck((input) => first.forward(input), [x()]);
    gradcheck(() => first.forward(x()), first.parameters());
  });

  it('lists its hook sites in order, with the layer index', () => {
    const model = new Blocks(TINY, 2);
    const block1 = model.blocks.items[1] as TransformerBlock;
    const points = listHookPoints(model.hooks, () => block1.forward(x()));
    expect(points.map((p) => p.name)).toEqual([
      'blocks.1.hook_resid_pre',
      'blocks.1.attn.hook_q',
      'blocks.1.attn.hook_k',
      'blocks.1.attn.hook_v',
      'blocks.1.attn.hook_pattern',
      'blocks.1.attn.hook_z',
      'blocks.1.attn.hook_out',
      'blocks.1.hook_resid_mid',
      'blocks.1.mlp.hook_pre',
      'blocks.1.mlp.hook_post',
      'blocks.1.mlp.hook_out',
      'blocks.1.hook_resid_post',
    ]);
    expect(points.every((p) => p.layer === 1)).toBe(true);
    expect(points.find((p) => p.name.endsWith('mlp.hook_post'))?.shape).toEqual([2, 4, 16]);
  });

  it('passes the residual stream straight through when both sublayers output zero', () => {
    const model = new Blocks(TINY);
    const input = x();
    const zero = (t: Tensor) => zeros(t.shape, t.dtype);
    const out = model.hooks.scoped(
      [
        ['blocks.0.attn.hook_out', zero],
        ['blocks.0.mlp.hook_out', zero],
      ],
      () => model.first.forward(input),
    );
    expect(Array.from(out.data)).toEqual(Array.from(input.data));
  });

  it('builds resid_mid and resid_post by adding the sublayer outputs', () => {
    const model = new Blocks(TINY);
    const seen = new Map<string, Tensor>();
    model.hooks.add(/./, (t, ctx) => {
      seen.set(ctx.name.replace('blocks.0.', ''), t);
    });
    model.first.forward(x());
    const get = (n: string) => seen.get(n) as Tensor;
    for (let i = 0; i < get('hook_resid_pre').numel; i++) {
      const mid =
        (get('hook_resid_pre').data[i] as number) + (get('attn.hook_out').data[i] as number);
      expect(get('hook_resid_mid').data[i]).toBeCloseTo(mid, 14);
      const post = mid + (get('mlp.hook_out').data[i] as number);
      expect(get('hook_resid_post').data[i]).toBeCloseTo(post, 14);
    }
  });
});

describe('MLP and LayerNorm modules', () => {
  it('MLP: hook_post is gelu(hook_pre), and it passes gradcheck', () => {
    const mlp = new MLP(6, 10, new Rng('mlp'), { dtype: 'f64' });
    const seen: Tensor[] = [];
    mlp.hooks.add(/hook_p/, (t) => {
      seen.push(t);
    });
    mlp.forward(randn([2, 3, 6], new Rng('in'), { dtype: 'f64' }));
    expect(Array.from(seen[1]?.data ?? [])).toEqual(Array.from(gelu(seen[0] as Tensor).data));
    mlp.hooks.clear();
    gradcheck(
      () => mlp.forward(randn([2, 3, 6], new Rng('in'), { dtype: 'f64' })),
      mlp.parameters(),
    );
  });

  it('LayerNorm module starts as plain normalization and names its parameters g and b', () => {
    const ln = new LayerNorm(5, { dtype: 'f64' });
    expect([...ln.namedParameters()].map(([n]) => n)).toEqual(['g', 'b']);
    const input = randn([3, 5], new Rng('ln'), { dtype: 'f64' });
    expect(Array.from(ln.forward(input).data)).toEqual(
      Array.from(layerNorm(input, ln.g, ln.b).data),
    );
  });
});
