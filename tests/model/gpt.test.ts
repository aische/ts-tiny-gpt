import { describe, expect, it } from 'vitest';
import { softmaxCrossEntropy } from '../../src/autograd/fused';
import { gradcheck } from '../../src/autograd/gradcheck';
import { backward, noGrad } from '../../src/autograd/graph';
import {
  countParams,
  DEFAULT_CONFIG,
  estimateFlops,
  estimateMemory,
  TEST_TINY_CONFIG,
  validateConfig,
  withVocab,
} from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { listHookPoints } from '../../src/nn/hooks';
import { fromArray, type Tensor } from '../../src/tensor/tensor';
import { Rng } from '../../src/util/rng';

const randomIds = (n: number, V: number, seed: string) => {
  const rng = new Rng(seed);
  return Array.from({ length: n }, () => rng.int(V));
};

describe('GPT at the spec configuration', () => {
  it('has 1,833,728 parameters (D-10), and 1,321,728 with a 4k vocabulary', () => {
    expect(new GPT(DEFAULT_CONFIG).paramCount()).toBe(1_833_728);
    expect(countParams(DEFAULT_CONFIG)).toBe(1_833_728);
    expect(new GPT(withVocab(DEFAULT_CONFIG, 4000)).paramCount()).toBe(1_321_728);
  });

  it('names its top-level parameters wte, wpe, blocks.*, ln_f.*', () => {
    const names = [...new GPT(TEST_TINY_CONFIG).namedParameters()].map(([n]) => n);
    expect(names.slice(0, 2)).toEqual(['wte', 'wpe']);
    expect(names.slice(-2)).toEqual(['ln_f.g', 'ln_f.b']);
    expect(names.filter((n) => n.startsWith('blocks.1.'))).toHaveLength(12);
    expect(names.some((n) => n.includes('head'))).toBe(false); // the head is tied to wte
  });

  it('starts with a loss close to ln V (it knows nothing yet)', () => {
    const model = new GPT(DEFAULT_CONFIG, { seed: 'init-loss' });
    const T = 128;
    const ids = randomIds(T + 1, DEFAULT_CONFIG.vocabSize, 'loss');
    const loss = noGrad(() =>
      softmaxCrossEntropy(model.logits(ids.slice(0, T), 1, T), ids.slice(1)),
    );
    expect(Math.abs(loss.item() - Math.log(DEFAULT_CONFIG.vocabSize))).toBeLessThan(0.1);
  });

  it('is deterministic for a seed', () => {
    const a = new GPT(TEST_TINY_CONFIG, { seed: 7 }).parameters();
    const b = new GPT(TEST_TINY_CONFIG, { seed: 7 }).parameters();
    a.forEach((t, i) => {
      expect(Array.from(t.data)).toEqual(Array.from((b[i] as Tensor).data));
    });
  });
});

describe('GPT at test size (f64)', () => {
  const V = TEST_TINY_CONFIG.vocabSize;
  const [B, T] = [2, 6];
  const ids = randomIds(B * T, V, 'tiny');
  const targets = randomIds(B * T, V, 'tiny-targets');

  it('produces logits [B, T, V] and lists its top-level hook sites', () => {
    const model = new GPT(TEST_TINY_CONFIG, { dtype: 'f64' });
    const points = listHookPoints(model.hooks, () => model.logits(ids, B, T));
    expect(points.at(-1)).toEqual({ name: 'hook_logits', shape: [B, T, V] });
    expect(points.at(-2)).toEqual({ name: 'ln_f.hook_normalized', shape: [B, T, 16] });
    expect(points).toHaveLength(2 + 2 * 12 + 2);
  });

  it('passes a full-model gradcheck of the loss with respect to every parameter', () => {
    const model = new GPT(TEST_TINY_CONFIG, { dtype: 'f64', seed: 'gc' });
    gradcheck(() => softmaxCrossEntropy(model.logits(ids, B, T), targets), model.parameters(), {
      maxChecksPerInput: 24,
    });
  });

  it('wte collects gradient from both the embedding lookup and the tied output head', () => {
    const lossGrad = (cutEmbedding: boolean) => {
      const model = new GPT(TEST_TINY_CONFIG, { dtype: 'f64', seed: 'tied' });
      if (cutEmbedding) {
        // Same values, but no graph: no gradient reaches wte through the lookup.
        model.hooks.add('hook_embed', (x) => fromArray(Array.from(x.data), x.shape, 'f64'));
      }
      backward(softmaxCrossEntropy(model.logits(ids, B, T), targets));
      return model.wte.grad as Tensor;
    };
    const full = lossGrad(false);
    const headOnly = lossGrad(true);
    const used = new Set(ids);
    for (let tok = 0; tok < V; tok++) {
      const fullRow = Array.from(full.data.slice(tok * 16, (tok + 1) * 16));
      const headRow = Array.from(headOnly.data.slice(tok * 16, (tok + 1) * 16));
      // Every vocabulary row gets gradient from the head (softmax touches all logits).
      expect(headRow.some((v) => v !== 0)).toBe(true);
      // Rows of tokens in the input also get the embedding's contribution.
      if (used.has(tok)) expect(fullRow).not.toEqual(headRow);
      else expect(fullRow).toEqual(headRow);
    }
  });
});

describe('config', () => {
  it('rejects inconsistent configurations with clear messages', () => {
    expect(() => validateConfig({ ...TEST_TINY_CONFIG, nHead: 3 })).toThrow(
      /dModel 16 is not divisible by nHead 3/,
    );
    expect(() => validateConfig({ ...TEST_TINY_CONFIG, nLayer: 0 })).toThrow(
      /nLayer must be a positive integer/,
    );
    expect(() => validateConfig({ ...TEST_TINY_CONFIG, vocabSize: 70_000 })).toThrow(
      /exceeds 65536/,
    );
    expect(() => new GPT({ ...TEST_TINY_CONFIG, dModel: 15 })).toThrow(/not divisible/);
  });

  it('estimates ≈24 GFLOP per training step at the spec size and ≈17.6 at vocab 4k (D-11)', () => {
    const spec = estimateFlops(DEFAULT_CONFIG, 16, 128);
    expect(spec.perToken).toEqual({
      blocks: 1_572_864,
      head: 2_048_000,
      attention: 262_144,
      total: 3_883_008,
    });
    expect(spec.trainingStep / 1e9).toBeCloseTo(23.86, 2);
    expect(estimateFlops(withVocab(DEFAULT_CONFIG, 4000), 16, 128).trainingStep / 1e9).toBeCloseTo(
      17.57,
      2,
    );
  });

  it('estimates memory: parameters, gradients, two Adam moments and activations', () => {
    const m = estimateMemory(DEFAULT_CONFIG, 16, 128);
    expect(m.parameters).toBe(1_833_728 * 4);
    expect(m.optimizer).toBe(2 * m.parameters);
    expect(m.total).toBe(4 * m.parameters + m.activations);
    expect(m.activations / 2 ** 20).toBeGreaterThan(200); // logits alone are 2048 × 8000 × 2 × 4 bytes ≈ 125 MiB
  });
});
