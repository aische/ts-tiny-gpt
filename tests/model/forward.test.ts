import { describe, expect, it } from 'vitest';
import { softmaxCrossEntropy } from '../../src/autograd/fused';
import { noGrad } from '../../src/autograd/graph';
import { scale } from '../../src/autograd/ops';
import { TEST_TINY_CONFIG } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { makeInputTargets } from '../../src/training/batching';
import { Rng } from '../../src/util/rng';

const V = TEST_TINY_CONFIG.vocabSize;
const randomIds = (n: number, seed: string) => {
  const rng = new Rng(seed);
  return Array.from({ length: n }, () => rng.int(V));
};

describe('makeInputTargets', () => {
  it('shifts targets one position ahead of the inputs', () => {
    const { inputs, targets } = makeInputTargets([10, 11, 12, 13, 14], 1, 3);
    expect(Array.from(inputs)).toEqual([11, 12, 13]);
    expect(Array.from(targets)).toEqual([12, 13, 14]);
  });

  it('rejects windows that do not fit', () => {
    expect(() => makeInputTargets([1, 2, 3], 0, 3)).toThrow(/window of 3 \+ 1 tokens at 0/);
    expect(() => makeInputTargets([1, 2, 3], -1, 1)).toThrow(RangeError);
    expect(() => makeInputTargets([1, 2, 3], 0, 0)).toThrow(RangeError);
  });
});

describe('GPT.forward', () => {
  const model = new GPT(TEST_TINY_CONFIG, { seed: 'forward' });

  it('returns the logits, and the loss only when targets are given', () => {
    const ids = randomIds(2 * 5, 'ids');
    const { logits, loss } = model.forward(ids, { B: 2, T: 5 });
    expect(logits.shape).toEqual([2, 5, V]);
    expect(loss).toBeUndefined();
    expect(Array.from(logits.data)).toEqual(Array.from(model.logits(ids, 2, 5).data));
  });

  it('computes the next-token loss from shifted targets, matching a hand computation', () => {
    // One window x[0..T]: inputs x[0..T−1], targets x[1..T].
    const T = 6;
    const window = randomIds(T + 1, 'window');
    const { inputs, targets } = makeInputTargets(window, 0, T);
    const { logits, loss } = model.forward(inputs, { B: 1, T, targets });

    let expected = 0;
    for (let t = 0; t < T; t++) {
      const row = Array.from(logits.data.slice(t * V, (t + 1) * V));
      const max = Math.max(...row);
      const logSumExp = max + Math.log(row.reduce((s, z) => s + Math.exp(z - max), 0));
      expected += logSumExp - (row[window[t + 1] as number] as number); // −log p(x[t+1] | x[0..t])
    }
    expect(loss?.item()).toBeCloseTo(expected / T, 5);
  });

  it('passes ignoreIndex through to the loss', () => {
    const ids = randomIds(4, 'ign');
    const targets = [1, -1, 2, -1];
    const { logits, loss } = model.forward(ids, { B: 1, T: 4, targets, ignoreIndex: -1 });
    expect(loss?.item()).toBe(softmaxCrossEntropy(logits, targets, { ignoreIndex: -1 }).item());
  });

  it('applies per-call hooks and removes them afterwards', () => {
    const ids = randomIds(3, 'hook');
    const plain = model.forward(ids, { B: 1, T: 3 }).logits;
    const doubled = model.forward(ids, {
      B: 1,
      T: 3,
      hooks: [['hook_logits', (x) => scale(x, 2)]],
    }).logits;
    expect(doubled.get(0, 2, 5)).toBeCloseTo(2 * plain.get(0, 2, 5), 6);
    expect(model.hooks.size).toBe(0);
  });

  it('builds the graph normally, and none inside noGrad', () => {
    const ids = randomIds(4, 'graph');
    const withGraph = model.forward(ids, { B: 1, T: 4, targets: randomIds(4, 't') });
    expect(withGraph.loss?.gradFn).not.toBeNull();
    const without = noGrad(() => model.forward(ids, { B: 1, T: 4, targets: randomIds(4, 't') }));
    expect(without.logits.gradFn).toBeNull();
    expect(without.loss?.gradFn).toBeNull();
    expect(without.loss?.requiresGrad).toBe(false);
  });

  it('rejects a targets array of the wrong length', () => {
    expect(() => model.forward(randomIds(4, 'x'), { B: 1, T: 4, targets: [1, 2] })).toThrow(
      /got 2 targets for B·T = 4/,
    );
  });
});

describe('GPT.predictNext', () => {
  const model = new GPT(TEST_TINY_CONFIG, { seed: 'predict' });

  it('equals the last row of the full logits, exactly', () => {
    for (const T of [1, 5, TEST_TINY_CONFIG.nCtx]) {
      const context = randomIds(T, `ctx${T}`);
      const full = model.logits(context, 1, T);
      expect(Array.from(model.predictNext(context))).toEqual(
        Array.from(full.data.slice((T - 1) * V, T * V)),
      );
    }
  });

  it('never builds a graph, even with gradients enabled', () => {
    const seen: boolean[] = [];
    model.hooks.add('hook_logits', (x) => {
      seen.push(x.gradFn === null);
    });
    model.predictNext(randomIds(4, 'nograph'));
    model.hooks.clear();
    expect(seen).toEqual([true]);
  });

  it('fires hook_logits with shape [1, 1, V]', () => {
    const shapes: (readonly number[])[] = [];
    model.hooks.scoped([['hook_logits', (x) => void shapes.push(x.shape)]], () =>
      model.predictNext([1, 2, 3]),
    );
    expect(shapes).toEqual([[1, 1, V]]);
  });

  it('rejects an empty context and one longer than the model can see', () => {
    expect(() => model.predictNext([])).toThrow(/context is empty/);
    expect(() => model.predictNext(randomIds(TEST_TINY_CONFIG.nCtx + 1, 'long'))).toThrow(
      /exceeds the context/,
    );
  });
});
