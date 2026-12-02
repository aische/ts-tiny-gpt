/**
 * Neuron analysis (spec §9.3, issue 705): what makes individual MLP neurons
 * (`blocks.<l>.mlp.hook_post`, after GELU) fire, judged from many examples.
 *
 * `sweep` streams a token sequence (e.g. the validation split) through the
 * model in overlapping windows, so every token is counted exactly once and
 * (except at the very start) with at least `minContext` tokens before it.
 * For every neuron it keeps, in bounded memory:
 *   - running statistics: count, mean, std (Welford), fraction > 0, min, max
 *   - a histogram over a fixed range (plus under- and overflow bins)
 *   - the top-k activations with their positions in the stream (a min-heap)
 *   - the activation summed per vocabulary token, for token rankings
 *
 * `conceptScore` compares a neuron's activation on two groups of texts
 * (e.g. animal words vs others) with sample sizes, effect size, a
 * permutation-test p-value and a bootstrap interval, because a difference
 * on a handful of examples is easy to over-read.
 */
import { noGrad } from '../autograd/graph';
import type { GPT } from '../model/gpt';
import type { Tokenizer } from '../tokenizer/tokenizer';
import { Rng } from '../util/rng';
import { type ActivationRecord, record } from './recorder';

export interface SweepOptions {
  /** Layers to analyse (default all). */
  layers?: number[];
  /** Window length (default the model's context, 128). */
  seqLen?: number;
  /** Tokens of context every counted token gets (default 32); windows overlap by this much. */
  minContext?: number;
  /** Windows per forward pass (default 8). */
  batchSize?: number;
  /** Top activations kept per neuron (default 20). */
  topK?: number;
  /** Histogram bins over `range` (default 60). */
  bins?: number;
  /** Histogram range (default [-0.2, 4]; GELU outputs are ≥ −0.17). */
  range?: [number, number];
  /** Called after each forward pass with tokens counted so far. */
  onProgress?: (counted: number, total: number) => void;
  /**
   * Sweep features derived from the MLP activations instead of the neurons
   * (e.g. a sparse autoencoder's, issue 901): `encode` maps one layer's
   * hook_post rows (rows × d_ff) to rows × `width` values. The result's
   * `dFF` is then `width`.
   */
  features?: {
    width: number;
    encode: (acts: Float32Array | Float64Array, rows: number, layer: number) => Float32Array;
  };
}

/** Window starts and the positions counted in each (every position exactly once). */
export function sweepWindows(
  length: number,
  seqLen: number,
  minContext: number,
): { start: number; length: number; countFrom: number }[] {
  if (!(minContext >= 0 && minContext < seqLen)) {
    throw new RangeError(`minContext must be in [0, ${seqLen}), got ${minContext}`);
  }
  const windows: { start: number; length: number; countFrom: number }[] = [];
  let counted = 0; // first position not yet counted
  for (let start = 0; counted < length; start += seqLen - minContext) {
    const len = Math.min(seqLen, length - start);
    windows.push({ start, length: len, countFrom: counted - start });
    counted = start + len;
  }
  return windows;
}

export interface NeuronSweep {
  layers: number[];
  dFF: number;
  vocabSize: number;
  topK: number;
  /** Tokens counted (each once). */
  tokens: number;
  range: [number, number];
  bins: number;
  /** Per neuron (layer-major: index = layerIndex · dFF + n): count, mean, std, fraction > 0, min, max. */
  count: Float64Array;
  mean: Float64Array;
  std: Float64Array;
  fracPositive: Float64Array;
  min: Float64Array;
  max: Float64Array;
  /** Per neuron: bins + 2 counts (underflow, bins…, overflow). */
  histogram: Uint32Array;
  /** Per neuron: topK activations, highest first, and their positions in the stream (−1 if unused). */
  topValues: Float32Array;
  topPositions: Int32Array;
  /** Per neuron × vocabulary token: summed activation; and occurrences per token. */
  tokenSums: Float32Array;
  tokenCounts: Uint32Array;
}

/** Index of (layer, neuron) in the per-neuron arrays. */
export const neuronIndex = (
  sweep: Pick<NeuronSweep, 'layers' | 'dFF'>,
  layer: number,
  neuron: number,
) => {
  const li = sweep.layers.indexOf(layer);
  if (li < 0 || neuron < 0 || neuron >= sweep.dFF)
    throw new RangeError(`no neuron ${layer}.${neuron} in this sweep`);
  return li * sweep.dFF + neuron;
};

export function sweep(
  model: GPT,
  tokens: ArrayLike<number>,
  options: SweepOptions = {},
): NeuronSweep {
  const { config } = model;
  const {
    layers = Array.from({ length: config.nLayer }, (_, l) => l),
    seqLen = config.nCtx,
    minContext = 32,
    batchSize = 8,
    topK = 20,
    bins = 60,
    range = [-0.2, 4],
    onProgress,
    features,
  } = options;
  if (seqLen > config.nCtx)
    throw new RangeError(`seqLen ${seqLen} exceeds the context ${config.nCtx}`);
  const { vocabSize: V } = config;
  const dFF = features?.width ?? config.dFF;
  const N = layers.length * dFF;
  const s: NeuronSweep = {
    layers: [...layers],
    dFF,
    vocabSize: V,
    topK,
    tokens: 0,
    range,
    bins,
    count: new Float64Array(N),
    mean: new Float64Array(N),
    std: new Float64Array(N), // holds M2 (sum of squared deviations) until the end
    fracPositive: new Float64Array(N), // holds the positive count until the end
    min: new Float64Array(N).fill(Number.POSITIVE_INFINITY),
    max: new Float64Array(N).fill(Number.NEGATIVE_INFINITY),
    histogram: new Uint32Array(N * (bins + 2)),
    topValues: new Float32Array(N * topK).fill(Number.NEGATIVE_INFINITY),
    topPositions: new Int32Array(N * topK).fill(-1),
    tokenSums: new Float32Array(N * V),
    tokenCounts: new Uint32Array(V),
  };
  const heapSize = new Int32Array(N);
  const [lo, hi] = range;
  const binWidth = (hi - lo) / bins;

  /** Min-heap on topValues of neuron i: keep the topK largest (ties keep the earlier position). */
  const offer = (i: number, v: number, pos: number) => {
    const base = i * topK;
    const vals = s.topValues;
    const poss = s.topPositions;
    let n = heapSize[i] as number;
    if (n < topK) {
      // sift up
      let c = n;
      heapSize[i] = n + 1;
      while (c > 0) {
        const p = (c - 1) >> 1;
        if ((vals[base + p] as number) <= v) break;
        vals[base + c] = vals[base + p] as number;
        poss[base + c] = poss[base + p] as number;
        c = p;
      }
      vals[base + c] = v;
      poss[base + c] = pos;
      return;
    }
    if (!(v > (vals[base] as number))) return; // not better than the smallest kept
    // replace the root, sift down
    n = topK;
    let c = 0;
    for (;;) {
      const l = 2 * c + 1;
      if (l >= n) break;
      const r = l + 1;
      const m = r < n && (vals[base + r] as number) < (vals[base + l] as number) ? r : l;
      if ((vals[base + m] as number) >= v) break;
      vals[base + c] = vals[base + m] as number;
      poss[base + c] = poss[base + m] as number;
      c = m;
    }
    vals[base + c] = v;
    poss[base + c] = pos;
  };

  const windows = sweepWindows(tokens.length, seqLen, minContext);
  const sites = new Set(layers.map((l) => `blocks.${l}.mlp.hook_post`));
  const captured = new Map<number, Float32Array | Float64Array>();
  for (let w0 = 0; w0 < windows.length; ) {
    // Batch windows of the same length (only the last one can be shorter).
    const len = (windows[w0] as { length: number }).length;
    let w1 = w0;
    while (
      w1 < windows.length &&
      w1 - w0 < batchSize &&
      (windows[w1] as { length: number }).length === len
    )
      w1++;
    const batch = windows.slice(w0, w1);
    const ids = new Int32Array(batch.length * len);
    batch.forEach((w, b) => {
      for (let t = 0; t < len; t++) ids[b * len + t] = tokens[w.start + t] as number;
    });
    captured.clear();
    noGrad(() =>
      model.hooks.scoped(
        [
          [
            (name: string) => sites.has(name),
            (act, ctx) => {
              captured.set(ctx.layer as number, act.data);
              return undefined;
            },
          ],
        ],
        () => model.forward(ids, { B: batch.length, T: len }),
      ),
    );
    if (features)
      for (const [layer, act] of captured)
        captured.set(layer, features.encode(act, batch.length * len, layer));

    batch.forEach((w, b) => {
      for (let t = Math.max(0, w.countFrom); t < len; t++) {
        const pos = w.start + t;
        const tok = ids[b * len + t] as number;
        s.tokenCounts[tok] = (s.tokenCounts[tok] as number) + 1;
        s.tokens++;
        layers.forEach((layer, li) => {
          const act = captured.get(layer) as Float32Array;
          const row = (b * len + t) * dFF;
          for (let n = 0; n < dFF; n++) {
            const v = act[row + n] as number;
            const i = li * dFF + n;
            // Welford's running mean and M2
            const c = (s.count[i] as number) + 1;
            s.count[i] = c;
            const delta = v - (s.mean[i] as number);
            s.mean[i] = (s.mean[i] as number) + delta / c;
            s.std[i] = (s.std[i] as number) + delta * (v - (s.mean[i] as number));
            if (v > 0) s.fracPositive[i] = (s.fracPositive[i] as number) + 1;
            if (v < (s.min[i] as number)) s.min[i] = v;
            if (v > (s.max[i] as number)) s.max[i] = v;
            const bin =
              v < lo
                ? 0
                : v >= hi
                  ? bins + 1
                  : 1 + Math.min(bins - 1, Math.floor((v - lo) / binWidth));
            const h = i * (bins + 2) + bin;
            s.histogram[h] = (s.histogram[h] as number) + 1;
            s.tokenSums[i * V + tok] = (s.tokenSums[i * V + tok] as number) + v;
            offer(i, v, pos);
          }
        });
      }
    });
    onProgress?.(s.tokens, tokens.length);
    w0 = w1;
  }

  // Finish: std from M2, fraction from count; sort each heap descending (ties: earlier position first).
  for (let i = 0; i < N; i++) {
    const c = s.count[i] as number;
    s.std[i] = c > 1 ? Math.sqrt((s.std[i] as number) / c) : 0;
    s.fracPositive[i] = c > 0 ? (s.fracPositive[i] as number) / c : 0;
    const base = i * topK;
    const n = heapSize[i] as number;
    const entries = Array.from(
      { length: n },
      (_, j) => [s.topValues[base + j] as number, s.topPositions[base + j] as number] as const,
    );
    entries.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    entries.forEach(([v, p], j) => {
      s.topValues[base + j] = v;
      s.topPositions[base + j] = p;
    });
  }
  return s;
}

export interface TokenRank {
  token: number;
  mean: number;
  count: number;
}

/**
 * Vocabulary tokens ranked by this neuron's mean activation on them, among
 * tokens seen at least `minCount` times (so a single occurrence can't top the list).
 */
export function rankTokens(
  s: NeuronSweep,
  layer: number,
  neuron: number,
  options: { minCount?: number; k?: number } = {},
): { top: TokenRank[]; bottom: TokenRank[] } {
  const { minCount = 5, k = 20 } = options;
  const i = neuronIndex(s, layer, neuron);
  const ranks: TokenRank[] = [];
  for (let t = 0; t < s.vocabSize; t++) {
    const count = s.tokenCounts[t] as number;
    if (count >= minCount)
      ranks.push({ token: t, mean: (s.tokenSums[i * s.vocabSize + t] as number) / count, count });
  }
  ranks.sort((a, b) => b.mean - a.mean || a.token - b.token);
  return { top: ranks.slice(0, k), bottom: ranks.slice(-k).reverse() };
}

/** The tokens around a position, with the position's index inside the returned slice. */
export function context(
  tokens: ArrayLike<number>,
  position: number,
  before = 12,
  after = 4,
): { ids: number[]; at: number } {
  const start = Math.max(0, position - before);
  const end = Math.min(tokens.length, position + after + 1);
  return {
    ids: Array.from({ length: end - start }, (_, j) => tokens[start + j] as number),
    at: position - start,
  };
}

export interface ConceptScore {
  layer: number;
  neuron: number;
  /** How each text is scored: the neuron's maximum or mean activation over its tokens. */
  statistic: 'max' | 'mean';
  positive: { n: number; mean: number; sd: number; scores: number[] };
  negative: { n: number; mean: number; sd: number; scores: number[] };
  /** positive.mean − negative.mean. */
  difference: number;
  /** Bootstrap 95% interval of the difference. */
  ci95: [number, number];
  /** Cohen's d with the pooled standard deviation. */
  effectSize: number;
  /** Two-sided permutation test: share of random relabellings with |difference| at least as large. */
  pValue: number;
  permutations: number;
}

const meanOf = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const sdOf = (xs: number[]) => {
  const m = meanOf(xs);
  return xs.length > 1 ? Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (xs.length - 1)) : 0;
};

/**
 * Does a neuron respond more to one group of texts than another? Each text
 * gets one score (max or mean activation over its tokens); the groups are
 * compared with an effect size, a permutation p-value and a bootstrap CI.
 */
export function conceptScore(
  model: GPT,
  tokenizer: Tokenizer,
  layer: number,
  neuron: number,
  positives: string[],
  negatives: string[],
  options: { statistic?: 'max' | 'mean'; permutations?: number; seed?: string } = {},
): ConceptScore {
  const { statistic = 'max', permutations = 5000, seed = 'concept' } = options;
  if (positives.length < 2 || negatives.length < 2) {
    throw new RangeError('conceptScore needs at least 2 texts per group (more is much better)');
  }
  const site = `blocks.${layer}.mlp.hook_post`;
  const score = (texts: string[]) => {
    const store = record(model, tokenizer, texts, { sites: site });
    return texts.map((_, i) => {
      const r = store.get(site, i);
      const width = r.shape[1] as number;
      const values = r.positions.map((_, p) => r.data[p * width + neuron] as number);
      return statistic === 'max' ? Math.max(...values) : meanOf(values);
    });
  };
  const pos = score(positives);
  const neg = score(negatives);
  const difference = meanOf(pos) - meanOf(neg);
  const pooled = Math.sqrt(
    ((pos.length - 1) * sdOf(pos) ** 2 + (neg.length - 1) * sdOf(neg) ** 2) /
      (pos.length + neg.length - 2),
  );

  const rng = new Rng(seed);
  const all = [...pos, ...neg];
  let extreme = 0;
  for (let p = 0; p < permutations; p++) {
    // Fisher–Yates shuffle, then split at the group sizes.
    const x = [...all];
    for (let i = x.length - 1; i > 0; i--) {
      const j = rng.int(i + 1);
      [x[i], x[j]] = [x[j] as number, x[i] as number];
    }
    const d = meanOf(x.slice(0, pos.length)) - meanOf(x.slice(pos.length));
    if (Math.abs(d) >= Math.abs(difference) - 1e-12) extreme++;
  }
  const boots: number[] = [];
  for (let b = 0; b < 2000; b++) {
    const sample = (xs: number[]) =>
      Array.from({ length: xs.length }, () => xs[rng.int(xs.length)] as number);
    boots.push(meanOf(sample(pos)) - meanOf(sample(neg)));
  }
  boots.sort((a, b) => a - b);
  return {
    layer,
    neuron,
    statistic,
    positive: { n: pos.length, mean: meanOf(pos), sd: sdOf(pos), scores: pos },
    negative: { n: neg.length, mean: meanOf(neg), sd: sdOf(neg), scores: neg },
    difference,
    ci95: [
      boots[Math.floor(0.025 * boots.length)] as number,
      boots[Math.floor(0.975 * boots.length)] as number,
    ],
    effectSize: pooled > 0 ? difference / pooled : 0,
    pValue: (extreme + 1) / (permutations + 1),
    permutations,
  };
}

/** One neuron's activation at every recorded position of an `mlp.hook_post` record. */
export function neuronValues(record: ActivationRecord, neuron: number): number[] {
  if (!/mlp\.hook_(post|pre)$/.test(record.site))
    throw new RangeError(`${record.site} is not an MLP site`);
  const width = record.shape[1] as number;
  if (neuron < 0 || neuron >= width)
    throw new RangeError(`neuron ${neuron} not in 0..${width - 1}`);
  return record.positions.map((_, p) => record.data[p * width + neuron] as number);
}

/**
 * Per layer, the k neurons with the highest activation anywhere in the
 * recorded text (and where): "which neurons does this text light up?".
 */
export function mostActive(
  records: ActivationRecord[],
  k = 5,
): { layer: number; neurons: { neuron: number; max: number; position: number }[] }[] {
  return records
    .filter((r) => /mlp\.hook_post$/.test(r.site))
    .map((r) => {
      const width = r.shape[1] as number;
      const best = Array.from({ length: width }, (_, n) => {
        let max = Number.NEGATIVE_INFINITY;
        let position = -1;
        r.positions.forEach((pos, p) => {
          const v = r.data[p * width + n] as number;
          if (v > max) {
            max = v;
            position = pos;
          }
        });
        return { neuron: n, max, position };
      });
      best.sort((a, b) => b.max - a.max || a.neuron - b.neuron);
      return { layer: r.layer as number, neurons: best.slice(0, k) };
    })
    .sort((a, b) => a.layer - b.layer);
}
