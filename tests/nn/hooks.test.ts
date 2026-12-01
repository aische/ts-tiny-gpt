import { describe, expect, it } from 'vitest';
import { backward } from '../../src/autograd/graph';
import { gelu, matmul, scale, sum } from '../../src/autograd/ops';
import { listHookPoints } from '../../src/nn/hooks';
import { normalInit } from '../../src/nn/init';
import { Module, ModuleList } from '../../src/nn/module';
import { fromArray, type Tensor, zeros } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

class ToyLayer extends Module {
  readonly W: Tensor;
  constructor(
    rng: Rng,
    readonly layer: number,
  ) {
    super();
    this.W = this.registerParam('W', normalInit([3, 3], rng, 0.5, 'f64'));
  }
  forward(x: Tensor): Tensor {
    const pre = this.hook('hook_pre', matmul(x, this.W), this.layer);
    return this.hook('hook_post', gelu(pre), this.layer);
  }
}

class ToyModel extends Module {
  readonly layers: ModuleList<ToyLayer>;
  constructor(seed = 'hooks') {
    super();
    const rng = new Rng(seed).fork('init');
    this.layers = this.registerModule(
      'layers',
      new ModuleList([new ToyLayer(rng, 0), new ToyLayer(rng, 1)]),
    );
  }
  forward(x: Tensor): Tensor {
    let h = x;
    for (const layer of this.layers) h = layer.forward(h);
    return this.hook('hook_out', h);
  }
}

const input = () =>
  fromArray(
    [
      [1, -0.5, 2],
      [0.3, 0.1, -1],
    ],
    undefined,
    'f64',
  );

describe('hooks', () => {
  it('shares one manager across the model, with full site names', () => {
    const model = new ToyModel();
    expect(model.layers.items[1]?.hooks).toBe(model.hooks);
    expect(
      listHookPoints(model.hooks, () => model.forward(input())).map((p) => [p.name, p.layer]),
    ).toEqual([
      ['layers.0.hook_pre', 0],
      ['layers.0.hook_post', 0],
      ['layers.1.hook_pre', 1],
      ['layers.1.hook_post', 1],
      ['hook_out', undefined],
    ]);
  });

  it('lets a reading hook see exactly the tensor that flows on', () => {
    const model = new ToyModel();
    let seen: Tensor | undefined;
    model.hooks.add('layers.0.hook_post', (act) => {
      seen = act;
    });
    const x = input();
    model.forward(x);
    const expected = gelu(matmul(x, model.layers.items[0]?.W as Tensor));
    expect(Array.from(seen?.data ?? [])).toEqual(Array.from(expected.data));
  });

  it('replaces activations downstream, and removing the hook restores the output bit-exactly', () => {
    const model = new ToyModel();
    const before = Array.from(model.forward(input()).data);
    const remove = model.hooks.add('layers.0.hook_post', (act) => zeros(act.shape, act.dtype));
    const ablated = Array.from(model.forward(input()).data);
    expect(ablated).not.toEqual(before);
    // With layer 0's output zeroed, layer 1 sees zeros: gelu(0 · W) = 0 everywhere.
    expect(ablated.every((v) => v === 0)).toBe(true);
    remove();
    expect(Array.from(model.forward(input()).data)).toEqual(before);
    expect(model.hooks.size).toBe(0);
  });

  it('selects sites by exact name, regular expression or predicate', () => {
    const model = new ToyModel();
    const seen: string[] = [];
    model.hooks.add(/hook_post$/, (_, ctx) => {
      seen.push(`re:${ctx.name}`);
    });
    model.hooks.add(
      (name) => name.startsWith('layers.1.'),
      (_, ctx) => {
        seen.push(`fn:${ctx.name}`);
      },
    );
    model.hooks.add('hook_out', (_, ctx) => {
      seen.push(`exact:${ctx.name}`);
    });
    model.forward(input());
    expect(seen).toEqual([
      're:layers.0.hook_post',
      'fn:layers.1.hook_pre',
      're:layers.1.hook_post',
      'fn:layers.1.hook_post',
      'exact:hook_out',
    ]);
    expect(model.hooks.has('layers.1.hook_pre')).toBe(true);
    expect(model.hooks.has('layers.0.hook_pre')).toBe(false);
  });

  it('runs several hooks on one site in order, each seeing the previous replacement', () => {
    const model = new ToyModel();
    const plain = model.forward(input());
    model.hooks.add('hook_out', (act) => scale(act, 2));
    model.hooks.add('hook_out', (act) => scale(act, 3));
    const out = model.forward(input());
    expect(out.get(0, 0)).toBeCloseTo(6 * plain.get(0, 0), 14);
  });

  it('rejects a replacement with a different shape or dtype', () => {
    const model = new ToyModel();
    model.hooks.add('layers.0.hook_pre', () => zeros([2, 4], 'f64'));
    expect(() => model.forward(input())).toThrow(
      /Hook at "layers.0.hook_pre" returned f64 \[2, 4\]; it must keep f64 \[2, 3\]/,
    );
    model.hooks.clear();
    model.hooks.add('layers.0.hook_pre', (act) => zeros(act.shape, 'f32'));
    expect(() => model.forward(input())).toThrow(/returned f32/);
  });

  it('scoped hooks are removed afterwards, even when the function throws', () => {
    const model = new ToyModel();
    const before = Array.from(model.forward(input()).data);
    const zeroed = model.hooks.scoped([['hook_out', (act) => zeros(act.shape, act.dtype)]], () =>
      Array.from(model.forward(input()).data),
    );
    expect(zeroed.every((v) => v === 0)).toBe(true);
    expect(() =>
      model.hooks.scoped([['hook_out', () => undefined]], () => {
        throw new Error('boom');
      }),
    ).toThrow('boom');
    expect(model.hooks.size).toBe(0);
    expect(Array.from(model.forward(input()).data)).toEqual(before);
  });

  it('keeps separate models apart', () => {
    const a = new ToyModel();
    const b = new ToyModel();
    a.hooks.add('hook_out', (act) => zeros(act.shape, act.dtype));
    expect(Array.from(b.forward(input()).data).some((v) => v !== 0)).toBe(true);
  });
});

describe('hooks and gradients', () => {
  const firstWeightGrad = (model: ToyModel) => model.layers.items[0]?.W.grad;

  it('a reading hook leaves gradients unchanged', () => {
    const plain = new ToyModel();
    backward(sum(plain.forward(input())));
    const hooked = new ToyModel();
    hooked.hooks.add(/.*/, () => undefined);
    backward(sum(hooked.forward(input())));
    expect(Array.from(firstWeightGrad(hooked)?.data ?? [])).toEqual(
      Array.from(firstWeightGrad(plain)?.data ?? []),
    );
  });

  it('a replacement computed from the activation keeps the gradient flowing', () => {
    const plain = new ToyModel();
    backward(sum(plain.forward(input())));
    const doubled = new ToyModel();
    doubled.hooks.add('hook_out', (act) => scale(act, 2));
    backward(sum(doubled.forward(input())));
    const g1 = Array.from(firstWeightGrad(plain)?.data ?? []);
    const g2 = Array.from(firstWeightGrad(doubled)?.data ?? []);
    g2.forEach((v, i) => {
      expect(v).toBeCloseTo(2 * (g1[i] as number), 13);
    });
  });

  it('a replacement built from scratch cuts the gradient to everything before the site', () => {
    const model = new ToyModel();
    // Replace layer 0's output with a copy that has no graph: same values, no history.
    model.hooks.add('layers.0.hook_post', (act) =>
      fromArray(Array.from(act.data), act.shape, 'f64'),
    );
    backward(sum(model.forward(input())));
    expect(firstWeightGrad(model)).toBeNull(); // layer 0 is before the cut: no gradient reaches it
    expect(model.layers.items[1]?.W.grad).not.toBeNull(); // layer 1 is after it and still learns
  });
});
