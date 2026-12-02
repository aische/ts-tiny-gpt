import { describe, expect, it } from 'vitest';
import { backward, noGrad, zeroGrad } from '../../src/autograd/graph';
import { sweep } from '../../src/interp/neurons';
import { record } from '../../src/interp/recorder';
import {
  collectActivations,
  evaluateSae,
  lossRecovered,
  SparseAutoencoder,
  spliceSae,
  trainSae,
} from '../../src/interp/sae';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { fromArray } from '../../src/tensor/tensor';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';
import { Rng } from '../../src/util/rng';

/**
 * Data made the way the SAE assumes: each row a sparse, non-negative
 * combination of `k` unit directions in `d` dimensions (k > d: superposition).
 */
function plantedData(d: number, k: number, rows: number, p: number, seed: string) {
  const rng = new Rng(seed);
  const dirs = Array.from({ length: k }, () => {
    const v = Float64Array.from({ length: d }, () => rng.normal());
    const n = Math.hypot(...v);
    return v.map((x) => x / n);
  });
  const data = new Float32Array(rows * d);
  for (let r = 0; r < rows; r++)
    for (let j = 0; j < k; j++)
      if (rng.uniform() < p) {
        const a = 0.5 + rng.uniform();
        for (let i = 0; i < d; i++)
          data[r * d + i] =
            (data[r * d + i] as number) + a * ((dirs[j] as Float64Array)[i] as number);
      }
  return { dirs, data };
}

describe('sparse autoencoder', () => {
  it('recovers planted sparse directions from their superposition', () => {
    const d = 8;
    const k = 16;
    const { dirs, data } = plantedData(d, k, 4096, 0.08, 'planted');
    const sae = new SparseAutoencoder(d, 32);
    sae.initialize(data, 4096, 'sae');
    const log = trainSae(sae, data, 4096, {
      epochs: 30,
      batchSize: 128,
      lr: 1e-2,
      l1: 1,
      seed: 'train',
      logEvery: 32,
    });
    expect(log.at(-1)?.mse).toBeLessThan((log[0] as { mse: number }).mse);
    const ev = evaluateSae(sae, data, 4096);
    // The L1 penalty shrinks activations, so reconstruction is good but not perfect.
    expect(ev.fve).toBeGreaterThan(0.85);
    expect(ev.l0).toBeLessThan(5); // the data has 16 · 0.08 ≈ 1.3 active directions per row
    // Every planted direction has a decoder row pointing the same way.
    const best = dirs.map((v) => {
      let max = -1;
      for (let j = 0; j < sae.nFeatures; j++) {
        let dot = 0;
        for (let i = 0; i < d; i++) dot += (v[i] as number) * (sae.wDec.data[j * d + i] as number);
        max = Math.max(max, dot);
      }
      return max;
    });
    expect(Math.min(...best)).toBeGreaterThan(0.9);
    expect(best.sort((a, b) => a - b)[k / 2]).toBeGreaterThan(0.97);
  });

  it('resamples dead features: they get new directions and fire again', () => {
    const d = 8;
    const { data } = plantedData(d, 16, 2048, 0.08, 'dead');
    const train = (resampleAt: number[]) => {
      const sae = new SparseAutoencoder(d, 32);
      sae.initialize(data, 2048, 'sae');
      // Kill half the features: a bias so negative they can never fire.
      for (let j = 0; j < 16; j++) sae.bEnc.data[j] = -1e4;
      const log = trainSae(sae, data, 2048, {
        epochs: 10,
        batchSize: 128,
        lr: 1e-2,
        l1: 1,
        seed: 'r',
        resampleAt,
        logEvery: 16,
      });
      return { log, ev: evaluateSae(sae, data, 2048) };
    };
    const without = train([]);
    expect(without.ev.dead).toBeGreaterThanOrEqual(16);
    const withResampling = train([0.3]);
    expect(withResampling.log.reduce((s, e) => s + e.resampled, 0)).toBeGreaterThanOrEqual(16);
    expect(withResampling.ev.dead).toBeLessThan(4);
    expect(withResampling.ev.fve).toBeGreaterThan(without.ev.fve);
  });

  it('keeps decoder rows at unit norm, with gradients orthogonal to them', () => {
    const { data } = plantedData(6, 10, 256, 0.2, 'norm');
    const sae = new SparseAutoencoder(6, 12);
    sae.initialize(data, 256, 'norm');
    const x = fromArray(
      Array.from(data.subarray(0, 64 * 6), (v) => v * sae.inputScale),
      [64, 6],
    );
    zeroGrad(sae.parameters());
    backward(sae.loss(x, 0.5).loss);
    sae.projectDecoderGrad();
    const g = sae.wDec.grad?.data as Float32Array;
    for (let j = 0; j < 12; j++) {
      let dot = 0;
      let norm = 0;
      for (let i = 0; i < 6; i++) {
        dot += (g[j * 6 + i] as number) * (sae.wDec.data[j * 6 + i] as number);
        norm += (sae.wDec.data[j * 6 + i] as number) ** 2;
      }
      expect(dot).toBeCloseTo(0, 5);
      expect(norm).toBeCloseTo(1, 5);
    }
    for (let i = 0; i < sae.wDec.numel; i++) sae.wDec.data[i] = (sae.wDec.data[i] as number) * 3;
    sae.normalizeDecoder();
    const row = Array.from(sae.wDec.data.subarray(0, 6));
    expect(Math.hypot(...row)).toBeCloseTo(1, 6);
  });

  it('encode/decode compute what the training loss computes, and survive saving', () => {
    const { data } = plantedData(6, 10, 300, 0.2, 'io');
    const sae = new SparseAutoencoder(6, 12);
    sae.initialize(data, 300, 'io');
    trainSae(sae, data, 300, { epochs: 2, batchSize: 50, lr: 1e-2, l1: 0.1, seed: 's' });
    const rows = 50;
    const x = data.subarray(0, rows * 6);
    const f = sae.encode(x, rows);
    const xHat = sae.decode(f, rows);
    // The loss's MSE is on scaled inputs: scale the raw error back.
    let se = 0;
    for (let i = 0; i < rows * 6; i++) se += ((x[i] as number) - (xHat[i] as number)) ** 2;
    const out = sae.loss(
      fromArray(
        Array.from(x, (v) => v * sae.inputScale),
        [rows, 6],
      ),
      0,
    );
    expect((se / rows) * sae.inputScale ** 2).toBeCloseTo(out.mse, 3);
    expect(f.filter((v) => v > 0).length / rows).toBeCloseTo(out.l0, 10);

    const copy = SparseAutoencoder.fromSafetensors(sae.toSafetensors({ site: 'test' }));
    expect(copy.inputScale).toBe(sae.inputScale);
    expect(Array.from(copy.encode(x, rows))).toEqual(Array.from(f));
    expect(() => SparseAutoencoder.fromSafetensors(new Uint8Array(16))).toThrow();
  });
});

describe('sparse autoencoders on a model', () => {
  const corpus = 'Now is the winter of our discontent made glorious summer by this sun of York. ';
  const tokenizer = new Tokenizer(
    trainBpe(corpus.repeat(10), { vocabSize: 300, specialTokens: [END_OF_TEXT] }),
  );
  const model = new GPT(withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize), { seed: 'sae' });
  const tokens = Uint16Array.from(tokenizer.encode(corpus.repeat(6)));
  const { dFF } = model.config;

  it('collects each token’s MLP activations once, as the model computes them', () => {
    const all = collectActivations(model, tokens, 1, { seqLen: 16, minContext: 4 });
    expect(all.rows).toBe(tokens.length);
    expect(Array.from(all.positions)).toEqual(Array.from({ length: tokens.length }, (_, i) => i));
    // Position 20 lies in the window starting at 12 (windows step by 16 − 4): run that window directly.
    let direct: Float32Array | null = null;
    noGrad(() =>
      model.hooks.scoped(
        [
          [
            'blocks.1.mlp.hook_post',
            (a) => {
              direct = Float32Array.from(a.data);
              return undefined;
            },
          ],
        ],
        () => model.forward(Int32Array.from(tokens.slice(12, 28)), { B: 1, T: 16 }),
      ),
    );
    const r = all.positions.indexOf(20);
    expect(Array.from(all.data.subarray(r * dFF, (r + 1) * dFF))).toEqual(
      Array.from((direct as unknown as Float32Array).subarray(8 * dFF, 9 * dFF)),
    );
    const some = collectActivations(model, tokens, 1, {
      seqLen: 16,
      minContext: 4,
      maxTokens: 100,
    });
    expect(some.rows).toBeLessThanOrEqual(tokens.length);
    expect(some.rows).toBeGreaterThan(40);
    expect(Array.from(some.data.subarray(0, dFF))).toEqual(Array.from(all.data.subarray(0, dFF)));
  });

  const act = collectActivations(model, tokens, 1, { seqLen: 16, minContext: 4 });
  const sae = new SparseAutoencoder(dFF, 2 * dFF);
  sae.initialize(act.data, act.rows, 'model');
  trainSae(sae, act.data, act.rows, { epochs: 20, batchSize: 64, lr: 3e-3, l1: 0.05, seed: 'm' });

  it('splices the reconstruction into the model and measures the loss it recovers', () => {
    const means = new Float64Array(dFF);
    for (let r = 0; r < act.rows; r++)
      for (let i = 0; i < dFF; i++)
        means[i] = (means[i] as number) + (act.data[r * dFF + i] as number) / act.rows;
    const r = lossRecovered(model, tokens, sae, 1, means, { batchSize: 2, maxBatches: 2 });
    for (const v of [r.clean, r.sae, r.zeroAblated, r.meanAblated]) expect(v).toBeGreaterThan(0);
    expect(r.recoveredVsZero).toBeCloseTo((r.zeroAblated - r.sae) / (r.zeroAblated - r.clean), 12);
    // The spliced activations are exactly decode(encode(x)).
    const ids = Array.from(tokens.slice(0, 16));
    const spliced = model.hooks.scoped([spliceSae(sae, 1)], () =>
      record(model, tokenizer, [tokenizer.decode(ids)], { sites: 'blocks.1.mlp.hook_post' }),
    );
    const clean = record(model, tokenizer, [tokenizer.decode(ids)], {
      sites: 'blocks.1.mlp.hook_post',
    });
    const x = clean.get('blocks.1.mlp.hook_post', 0).data;
    const rows = x.length / dFF;
    expect(Array.from(spliced.get('blocks.1.mlp.hook_post', 0).data)).toEqual(
      Array.from(sae.decode(sae.encode(x, rows), rows)),
    );
  });

  it('the neuron sweep sweeps SAE features through `features`', () => {
    const options = { layers: [1], seqLen: 16, minContext: 4, topK: 5 };
    const neurons = sweep(model, tokens, options);
    const identity = sweep(model, tokens, {
      ...options,
      features: { width: dFF, encode: (a) => Float32Array.from(a) },
    });
    expect(identity).toEqual(neurons);
    const features = sweep(model, tokens, {
      ...options,
      range: [0, 4],
      features: { width: sae.nFeatures, encode: (a, rows) => sae.encode(a, rows) },
    });
    expect(features.dFF).toBe(sae.nFeatures);
    expect(features.tokens).toBe(tokens.length);
    // A feature's top activation is the largest value encode() gives it anywhere.
    const f = sae.encode(act.data, act.rows);
    let max = 0;
    for (let r = 0; r < act.rows; r++) max = Math.max(max, f[r * sae.nFeatures + 3] as number);
    expect(features.topValues[3 * 5]).toBe(Math.fround(max));
  });
});
