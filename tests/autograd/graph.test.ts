import { describe, expect, it } from 'vitest';
import {
  backward,
  detach,
  gradOf,
  isGradEnabled,
  noGrad,
  printGraph,
  record,
  topologicalOrder,
  zeroGrad,
} from '../../src/autograd/graph';
import { fromArray, scalar, type Tensor } from '../../src/tensor/tensor';

// Minimal test ops on single values, so the engine is tested on its own
// (the real tensor ops come in issue 204).

const leaf = (v: number, name?: string) => {
  const t = scalar(v, 'f64');
  t.requiresGrad = true;
  if (name) t.name = name;
  return t;
};

/** Add `v` to the (single-value) gradient of `t`. */
const addGrad = (t: Tensor, v: number) => {
  const g = gradOf(t).data;
  g[0] = (g[0] as number) + v;
};

function add(a: Tensor, b: Tensor): Tensor {
  const out = scalar(a.item() + b.item(), 'f64');
  return record(out, 'add', [a, b], (g) => {
    if (a.requiresGrad) addGrad(a, g.item());
    if (b.requiresGrad) addGrad(b, g.item());
  });
}

function mul(a: Tensor, b: Tensor): Tensor {
  const av = a.item();
  const bv = b.item();
  const out = scalar(av * bv, 'f64');
  return record(out, 'mul', [a, b], (g) => {
    if (a.requiresGrad) addGrad(a, g.item() * bv);
    if (b.requiresGrad) addGrad(b, g.item() * av);
  });
}

describe('backward', () => {
  it('computes hand-derived gradients for f = (a·b + a)·b', () => {
    // f = a·b² + a·b, so ∂f/∂a = b² + b and ∂f/∂b = 2ab + a. At a = 2, b = 3: f = 24, 12, 14.
    const a = leaf(2);
    const b = leaf(3);
    const f = mul(add(mul(a, b), a), b);
    expect(f.item()).toBe(24);
    backward(f);
    expect(a.grad?.item()).toBe(12);
    expect(b.grad?.item()).toBe(14);
  });

  it('sums the gradients of a tensor used in several places (diamond)', () => {
    // z = 2x + 3x through two separate branches: dz/dx = 5.
    const x = leaf(7);
    const z = add(mul(x, scalar(2, 'f64')), mul(x, scalar(3, 'f64')));
    backward(z);
    expect(x.grad?.item()).toBe(5);
  });

  it('accumulates leaf gradients across separate backward calls until zeroGrad', () => {
    const x = leaf(1);
    backward(mul(x, scalar(4, 'f64')));
    backward(mul(x, scalar(4, 'f64')));
    expect(x.grad?.item()).toBe(8);
    zeroGrad([x]);
    expect(x.grad?.item()).toBe(0);
  });

  it('does not track constants', () => {
    const c = scalar(5, 'f64');
    const x = leaf(1);
    backward(mul(x, c));
    expect(c.grad).toBeNull();
    expect(mul(c, c).gradFn).toBeNull();
    expect(mul(c, c).requiresGrad).toBe(false);
  });

  it('drops intermediate gradients but keeps leaf gradients', () => {
    const x = leaf(3);
    const y = mul(x, x);
    const z = mul(y, scalar(2, 'f64'));
    backward(z);
    expect(x.grad?.item()).toBe(12); // d(2x²)/dx = 4x
    expect(y.grad).toBeNull();
    expect(z.grad).toBeNull();
  });

  it('handles a chain of 10,000 ops without overflowing the stack', () => {
    const x = leaf(0);
    let y = x;
    for (let i = 0; i < 10_000; i++) y = add(y, scalar(1, 'f64'));
    expect(y.item()).toBe(10_000);
    backward(y);
    expect(x.grad?.item()).toBe(1);
  });

  it('accepts an explicit seed gradient, and requires one for non-scalar roots', () => {
    const x = leaf(2);
    backward(mul(x, scalar(3, 'f64')), { grad: scalar(10, 'f64') });
    expect(x.grad?.item()).toBe(30);

    const v = fromArray([1, 2], undefined, 'f64');
    v.requiresGrad = true;
    expect(() => backward(v)).toThrow(/pass \{ grad \}/);
    expect(() => backward(v, { grad: scalar(1, 'f64') })).toThrow(/doesn't match/);
  });

  it('refuses to start from a tensor that needs no gradient', () => {
    expect(() => backward(scalar(1))).toThrow(/does not depend on anything/);
  });
});

describe('graph release', () => {
  it('frees the graph after backward so intermediates forget their inputs', () => {
    const a = leaf(2);
    const b = leaf(3);
    const ab = mul(a, b);
    const f = add(ab, a);
    expect(ab.gradFn?.inputs).toEqual([a, b]);
    backward(f);
    expect(ab.gradFn?.inputs).toEqual([]);
    expect(ab.gradFn?.freed).toBe(true);
    expect(f.gradFn?.inputs).toEqual([]);
    expect(a.gradFn).toBeNull(); // leaves are untouched
  });

  it('throws a clear error on a second backward, unless the graph was retained', () => {
    const x = leaf(2);
    const y = mul(x, x);
    backward(y);
    expect(() => backward(y)).toThrow(/graph through "mul" was already freed/);

    const u = leaf(2);
    const v = mul(u, u);
    backward(v, { retainGraph: true });
    backward(v);
    expect(u.grad?.item()).toBe(8); // 2 × (2u)
  });

  it('throws when a new graph reuses a tensor whose graph was freed', () => {
    const x = leaf(2);
    const h = mul(x, x);
    backward(h);
    expect(() => backward(add(h, scalar(1, 'f64')))).toThrow(/already freed/);
  });
});

describe('noGrad', () => {
  it('stops recording inside, and restores the mode afterwards', () => {
    const x = leaf(1);
    expect(isGradEnabled()).toBe(true);
    const y = noGrad(() => {
      expect(isGradEnabled()).toBe(false);
      return mul(x, x);
    });
    expect(y.gradFn).toBeNull();
    expect(y.requiresGrad).toBe(false);
    expect(isGradEnabled()).toBe(true);
  });

  it('nests, and restores the mode even when the function throws', () => {
    noGrad(() => {
      noGrad(() => undefined);
      expect(isGradEnabled()).toBe(false);
    });
    expect(() =>
      noGrad(() => {
        throw new Error('boom');
      }),
    ).toThrow('boom');
    expect(isGradEnabled()).toBe(true);
  });
});

describe('helpers', () => {
  it('detach shares data but cuts the graph', () => {
    const x = leaf(3);
    const y = mul(x, x);
    const d = detach(y);
    expect(d.data).toBe(y.data);
    expect(d.requiresGrad).toBe(false);
    expect(d.gradFn).toBeNull();
    expect(mul(d, scalar(2, 'f64')).gradFn).toBeNull();
  });

  it('gradOf creates a zero gradient of the same shape and dtype once', () => {
    const t = fromArray([[1, 2, 3]], undefined, 'f64');
    const g = gradOf(t);
    expect(g.shape).toEqual([1, 3]);
    expect(g.dtype).toBe('f64');
    expect(Array.from(g.data)).toEqual([0, 0, 0]);
    expect(gradOf(t)).toBe(g);
  });

  it('topologicalOrder lists every tensor after its inputs', () => {
    const a = leaf(1, 'a');
    const b = leaf(2, 'b');
    const c = mul(a, b);
    const d = add(c, a);
    const order = topologicalOrder(d);
    expect(order).toHaveLength(4);
    const pos = (t: Tensor) => order.indexOf(t);
    expect(pos(a)).toBeLessThan(pos(c));
    expect(pos(b)).toBeLessThan(pos(c));
    expect(pos(c)).toBeLessThan(pos(d));
    expect(order.at(-1)).toBe(d);
  });

  it('printGraph shows ops, shapes, names and inputs', () => {
    const a = leaf(1, 'a');
    const b = leaf(2, 'b');
    const text = printGraph(add(mul(a, b), scalar(1, 'f64')));
    expect(text).toBe(
      ['#0 leaf [] "a"', '#1 leaf [] "b"', '#2 mul [] ← #0, #1', '#3 add [] ← #2, const'].join(
        '\n',
      ),
    );
  });
});
