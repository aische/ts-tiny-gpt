import { describe, expect, it } from 'vitest';
import { gradcheck } from '../../src/autograd/gradcheck';
import { GPT2_INIT_STD, normalInit, residualStd, xavierStd } from '../../src/nn/init';
import { Linear, linear } from '../../src/nn/linear';
import { decays, defaultParamGroups, Module, ModuleList } from '../../src/nn/module';
import { AdamW } from '../../src/optim/adamw';
import { fromArray, ones, type Tensor, zeros } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

/** A block shaped like a Transformer block's parameters, built before its parent knows about it. */
class ToyBlock extends Module {
  readonly w: Tensor;
  readonly g: Tensor;
  constructor(rng: Rng) {
    super();
    this.w = this.registerParam('w', normalInit([2, 3], rng, GPT2_INIT_STD));
    this.g = this.registerParam('g', ones([3]));
  }
}

class ToyModel extends Module {
  readonly wte: Tensor;
  readonly blocks: ModuleList<ToyBlock>;
  readonly head: Linear;
  constructor(seed: string) {
    super();
    const rng = new Rng(seed).fork('init');
    this.wte = this.registerParam('wte', normalInit([10, 2], rng, GPT2_INIT_STD), { decay: false });
    this.blocks = this.registerModule(
      'blocks',
      new ModuleList([new ToyBlock(rng), new ToyBlock(rng)]),
    );
    this.head = this.registerModule('head', new Linear(3, 4, rng));
  }
}

describe('Module', () => {
  const model = new ToyModel('toy');

  it('names parameters by their dotted path, in registration order', () => {
    expect([...model.namedParameters()].map(([name]) => name)).toEqual([
      'wte',
      'blocks.0.w',
      'blocks.0.g',
      'blocks.1.w',
      'blocks.1.g',
      'head.W',
      'head.b',
    ]);
  });

  it('sets tensor.name to the full path even though children are built before their parents', () => {
    expect(model.blocks.items[1]?.w.name).toBe('blocks.1.w');
    expect(model.head.b?.name).toBe('head.b');
    expect(model.blocks.items[0]?.path).toBe('blocks.0');
  });

  it('marks every parameter as requiring a gradient', () => {
    expect(model.parameters().every((t) => t.requiresGrad)).toBe(true);
  });

  it('lists sub-modules with their paths', () => {
    expect([...model.namedModules()].map(([name]) => name)).toEqual([
      'blocks',
      'blocks.0',
      'blocks.1',
      'head',
    ]);
    expect([...model.blocks].length).toBe(2);
    expect(model.blocks.length).toBe(2);
  });

  it('counts parameters and builds a table whose shares sum to 1', () => {
    // wte 20 + 2 × (w 6 + g 3) + head W 12 + b 4 = 54
    expect(model.paramCount()).toBe(54);
    const rows = model.paramRows();
    expect(rows.reduce((s, r) => s + r.count, 0)).toBe(54);
    expect(rows.reduce((s, r) => s + r.share, 0)).toBeCloseTo(1, 12);
    const table = model.paramTable();
    expect(table).toContain('parameter');
    expect(table).toMatch(/blocks\.1\.w\s+\[2, 3\]\s+6\s+11\.1%/);
    expect(table).toMatch(/total\s+54\s+100\.0%/);
  });

  it('initializes identically from the same seed, differently from another', () => {
    const a = new ToyModel('same').parameters();
    const b = new ToyModel('same').parameters();
    const c = new ToyModel('other').parameters();
    a.forEach((t, i) => {
      expect(Array.from(t.data)).toEqual(Array.from((b[i] as Tensor).data));
    });
    expect(Array.from((a[0] as Tensor).data)).not.toEqual(Array.from((c[0] as Tensor).data));
  });

  it('rejects duplicate and dotted names', () => {
    class Bad extends Module {
      constructor(name: string, twice: boolean) {
        super();
        this.registerParam(name, zeros([1]));
        if (twice) this.registerParam(name, zeros([1]));
      }
    }
    expect(() => new Bad('w', true)).toThrow(/"w" is already registered/);
    expect(() => new Bad('a.b', false)).toThrow(/Invalid name "a.b"/);
  });
});

describe('defaultParamGroups', () => {
  it('decays matrices only: not biases, vectors or tables marked decay: false', () => {
    const model = new ToyModel('groups');
    const [decayGroup, noDecayGroup] = defaultParamGroups(model, 0.1);
    expect(decayGroup?.weightDecay).toBe(0.1);
    expect(noDecayGroup?.weightDecay).toBe(0);
    expect(decayGroup?.params.map((t) => t.name)).toEqual(['blocks.0.w', 'blocks.1.w', 'head.W']);
    expect(noDecayGroup?.params.map((t) => t.name)).toEqual([
      'wte',
      'blocks.0.g',
      'blocks.1.g',
      'head.b',
    ]);
    expect(decays(model.wte)).toBe(false);
    expect(() => decays(zeros([2]))).toThrow(/not a registered parameter/);
    expect(() => new AdamW(defaultParamGroups(model, 0.1), { lr: 1e-3 })).not.toThrow();
  });
});

describe('Linear', () => {
  it('computes x·W + b with W stored as [in, out]', () => {
    const layer = new Linear(2, 3, new Rng(1));
    layer.W.data.set([1, 2, 3, 4, 5, 6]);
    layer.b?.data.set([10, 20, 30]);
    expect(layer.forward(fromArray([[1, 1]])).toArray()).toEqual([[15, 27, 39]]);
    expect(new Linear(2, 3, new Rng(1), { bias: false }).b).toBeNull();
  });

  it('passes gradcheck for x, W and b', () => {
    const rng = new Rng('lin');
    const layer = new Linear(4, 3, rng, { dtype: 'f64' });
    const x = normalInit([2, 5, 4], rng, 1, 'f64');
    gradcheck((xx, W, b) => linear(xx, W, b), [x, layer.W, layer.b as Tensor]);
  });

  it('uses Xavier initialization by default', () => {
    const layer = new Linear(200, 300, new Rng(2));
    const values = Array.from(layer.W.data);
    const std = Math.sqrt(values.reduce((s, v) => s + v * v, 0) / values.length);
    expect(Math.abs(std - xavierStd(200, 300))).toBeLessThan(0.002);
  });
});

describe('init helpers', () => {
  it('scales residual projections by 1/√(2·nLayer)', () => {
    expect(residualStd(4)).toBeCloseTo(0.02 / Math.sqrt(8), 15);
    expect(residualStd(1, 1)).toBeCloseTo(1 / Math.SQRT2, 15);
  });
});
