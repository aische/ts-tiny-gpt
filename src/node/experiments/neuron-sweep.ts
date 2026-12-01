/**
 * Neuron sweep (issue 705): stream a dataset split through the model and
 * record what makes every MLP neuron fire. Writes the store read by the
 * Neuron Explorer (neurons.safetensors + neurons.json; the safetensors file
 * is gitignored and regenerated with `pnpm exp rerun`).
 */
import { encodeSweep } from '../../interp/neuron-store';
import { context, neuronIndex, rankTokens, sweep } from '../../interp/neurons';
import type { ExperimentContext, Runner } from './framework';

const defaults = {
  split: 'val' as 'val' | 'train',
  /** Layers to sweep; null = all. */
  layers: null as number[] | null,
  /** Window length; null = the model's context. */
  seqLen: null as number | null,
  minContext: 32,
  batchSize: 8,
  topK: 20,
};
type Config = typeof defaults;

async function run(ctx: ExperimentContext, config: Config) {
  const ckpt = ctx.checkpoint as NonNullable<ExperimentContext['checkpoint']>;
  const { model } = ckpt;
  const ds = ctx.dataset as NonNullable<ExperimentContext['dataset']>;
  const dataset = ds.data;
  if (dataset.tokenizer.vocabSize !== model.config.vocabSize) {
    throw new Error(
      `${ds.ref.dir}: vocabulary ${dataset.tokenizer.vocabSize} doesn't match the model's ${model.config.vocabSize}`,
    );
  }
  const tokens = config.split === 'val' ? dataset.val : dataset.train;
  const options = {
    layers: config.layers ?? Array.from({ length: model.config.nLayer }, (_, l) => l),
    seqLen: config.seqLen ?? model.config.nCtx,
    minContext: config.minContext,
    batchSize: config.batchSize,
    topK: config.topK,
  };
  const { layers } = options;
  ctx.log(
    `sweeping ${tokens.length.toLocaleString('en')} ${config.split} tokens: ${layers.length} layers × ${model.config.dFF} neurons…`,
  );
  let peakRss = process.memoryUsage().rss;
  const t0 = performance.now();
  const result = sweep(model, tokens, {
    ...options,
    onProgress: () => {
      peakRss = Math.max(peakRss, process.memoryUsage().rss);
    },
  });
  const sweepMs = performance.now() - t0;

  const { tokenizer } = dataset;
  const show = (ids: number[]) => tokenizer.decode(ids);
  const describe = (layer: number, n: number) => {
    const i = neuronIndex(result, layer, n);
    const top = Array.from({ length: Math.min(5, result.topK) }, (_, j) => {
      const position = result.topPositions[i * result.topK + j] as number;
      const c = context(tokens, position, 12, 3);
      return {
        value: Number((result.topValues[i * result.topK + j] as number).toFixed(3)),
        position,
        before: show(c.ids.slice(0, c.at)),
        token: show([c.ids[c.at] as number]),
        after: show(c.ids.slice(c.at + 1)),
      };
    });
    const ranks = rankTokens(result, layer, n, { k: 8 });
    return {
      layer,
      neuron: n,
      max: Number((result.max[i] as number).toFixed(3)),
      mean: Number((result.mean[i] as number).toFixed(4)),
      fracPositive: Number((result.fracPositive[i] as number).toFixed(3)),
      topContexts: top,
      topTokens: ranks.top.map((r) => ({
        token: show([r.token]),
        mean: Number(r.mean.toFixed(3)),
        count: r.count,
      })),
    };
  };
  const perLayer = layers.map((layer) => {
    const idx = Array.from({ length: model.config.dFF }, (_, n) => neuronIndex(result, layer, n));
    const maxes = idx.map((i) => result.max[i] as number);
    const fracs = idx.map((i) => result.fracPositive[i] as number);
    const byMax = [...maxes.keys()].sort((a, b) => (maxes[b] as number) - (maxes[a] as number));
    return {
      layer,
      meanFracPositive: Number((fracs.reduce((a, b) => a + b, 0) / fracs.length).toFixed(3)),
      /** Neurons whose activation never exceeded 0.01 on any token. */
      nearlyDead: maxes.filter((m) => m <= 0.01).length,
      /** Neurons positive on fewer than 1% of tokens (sparse "feature detectors"). */
      sparse: fracs.filter((f) => f < 0.01).length,
      maxActivation: Number((maxes[byMax[0] as number] as number).toFixed(3)),
      highlights: byMax.slice(0, 3).map((n) => describe(layer, n)),
    };
  });
  const source = {
    checkpoint: ckpt.ref.path,
    modelSha256: ckpt.ref.modelSha256,
    data: { dir: ds.ref.dir, manifestHash: dataset.manifestHash, split: config.split },
    options,
  };
  const store = encodeSweep(result, { source });
  const results = {
    tokens: result.tokens,
    neurons: layers.length * model.config.dFF,
    sweepSeconds: Number((sweepMs / 1000).toFixed(1)),
    tokensPerSecond: Math.round(result.tokens / (sweepMs / 1000)),
    peakRssMiB: Math.round(peakRss / 2 ** 20),
    storeBytes: store['neurons.safetensors'].byteLength,
    perLayer,
  };
  ctx.log(
    `done in ${results.sweepSeconds} s (${results.tokensPerSecond.toLocaleString('en')} tokens/s)`,
  );
  return { results, files: { ...store } };
}

export const neuronSweep: Runner<Config> = {
  name: 'neuron-sweep',
  description:
    'Record what makes every MLP neuron fire over a dataset split (spec §9.3); read by the Neuron Explorer',
  needs: { checkpoint: true, dataset: 'prepared' },
  defaultCheckpoint: 'checkpoints/shakespeare-baseline/step-002250',
  defaults,
  volatile: ['sweepSeconds', 'tokensPerSecond', 'peakRssMiB'],
  compareFiles: ['neurons.safetensors', 'neurons.json'],
  run,
  fromLegacy: (legacy) => {
    const data = legacy.data as { split: 'val' | 'train' };
    const o = legacy.options as {
      layers: number[];
      seqLen: number;
      minContext: number;
      batchSize: number;
      topK: number;
    };
    return {
      config: {
        split: data.split,
        layers: o.layers,
        seqLen: o.seqLen,
        minContext: o.minContext,
        batchSize: o.batchSize,
        topK: o.topK,
      },
      checkpoint: legacy.checkpoint as string,
    };
  },
};
