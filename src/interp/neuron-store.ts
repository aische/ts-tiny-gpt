/**
 * Saving neuron sweeps (issue 705) so the Neuron Explorer (706) can show them
 * without recomputing: `neurons.safetensors` (numbers) + `neurons.json`
 * (what was swept). The per-token activation sums (neurons × vocabulary,
 * ~33 MB) are reduced to each neuron's top and bottom tokens.
 *
 * Top examples are stored as positions in the swept token stream; their text
 * comes from that stream (the dataset is identified by its manifest hash).
 */

import { decodeSafetensors, encodeSafetensors } from '../io/safetensors';
import { Tensor } from '../tensor/tensor';
import { type NeuronSweep, neuronIndex, rankTokens, type TokenRank } from './neurons';

export const NEURON_STORE_VERSION = 1;

export interface SweepMeta {
  version: number;
  layers: number[];
  dFF: number;
  vocabSize: number;
  topK: number;
  tokens: number;
  range: [number, number];
  bins: number;
  /** Token rankings kept per neuron, and the minimum occurrences for a token to be ranked. */
  rankK: number;
  rankMinCount: number;
  /** Free-form provenance (checkpoint, dataset, options), written by the caller. */
  source?: Record<string, unknown>;
}

export interface SweepFiles {
  'neurons.safetensors': Uint8Array;
  'neurons.json': string;
}

const STATS = ['count', 'mean', 'std', 'fracPositive', 'min', 'max'] as const;
export type StatName = (typeof STATS)[number];

export function encodeSweep(
  s: NeuronSweep,
  options: { rankK?: number; rankMinCount?: number; source?: Record<string, unknown> } = {},
): SweepFiles {
  const { rankK = 20, rankMinCount = 5, source } = options;
  const N = s.layers.length * s.dFF;
  if (s.tokens >= 2 ** 24) throw new RangeError('positions above 2^24 do not fit in f32');
  const stats = new Float32Array(N * STATS.length);
  for (let i = 0; i < N; i++)
    STATS.forEach((k, j) => {
      stats[i * STATS.length + j] = s[k][i] as number;
    });
  const ranks = { top: [] as TokenRank[][], bottom: [] as TokenRank[][] };
  for (const layer of s.layers) {
    for (let n = 0; n < s.dFF; n++) {
      const r = rankTokens(s, layer, n, { k: rankK, minCount: rankMinCount });
      ranks.top.push(r.top);
      ranks.bottom.push(r.bottom);
    }
  }
  const table = (lists: TokenRank[][], key: keyof TokenRank) => {
    const out = new Float32Array(N * rankK).fill(-1);
    lists.forEach((list, i) => {
      list.forEach((r, j) => {
        out[i * rankK + j] = r[key];
      });
    });
    return new Tensor(out, [N, rankK]);
  };
  const tensors: Record<string, Tensor> = {
    stats: new Tensor(stats, [N, STATS.length]),
    histogram: new Tensor(Float32Array.from(s.histogram), [N, s.bins + 2]),
    topValues: new Tensor(s.topValues.slice(), [N, s.topK]),
    topPositions: new Tensor(Float32Array.from(s.topPositions), [N, s.topK]),
    rankTopToken: table(ranks.top, 'token'),
    rankTopMean: table(ranks.top, 'mean'),
    rankTopCount: table(ranks.top, 'count'),
    rankBottomToken: table(ranks.bottom, 'token'),
    rankBottomMean: table(ranks.bottom, 'mean'),
    rankBottomCount: table(ranks.bottom, 'count'),
  };
  const meta: SweepMeta = {
    version: NEURON_STORE_VERSION,
    layers: s.layers,
    dFF: s.dFF,
    vocabSize: s.vocabSize,
    topK: s.topK,
    tokens: s.tokens,
    range: s.range,
    bins: s.bins,
    rankK,
    rankMinCount,
    ...(source ? { source } : {}),
  };
  return {
    'neurons.safetensors': encodeSafetensors(tensors, { format: 'tinygpt-neuron-sweep' }),
    'neurons.json': `${JSON.stringify(meta, null, 2)}\n`,
  };
}

/** A loaded sweep with per-neuron lookups. */
export class SavedSweep {
  private readonly t: Record<string, Tensor>;

  constructor(
    readonly meta: SweepMeta,
    tensors: Record<string, Tensor>,
  ) {
    this.t = tensors;
  }

  private row(name: string, layer: number, neuron: number): Float32Array | Float64Array {
    const t = this.t[name] as Tensor;
    const width = t.shape[1] as number;
    const i = neuronIndex(this.meta, layer, neuron);
    return t.data.subarray(i * width, (i + 1) * width);
  }

  stats(layer: number, neuron: number): Record<StatName, number> {
    const r = this.row('stats', layer, neuron);
    return Object.fromEntries(STATS.map((k, j) => [k, r[j] as number])) as Record<StatName, number>;
  }

  /** One stat for every neuron of a layer (e.g. to colour an overview grid). */
  statForLayer(layer: number, stat: StatName): Float32Array {
    const j = STATS.indexOf(stat);
    return Float32Array.from(
      { length: this.meta.dFF },
      (_, n) => this.row('stats', layer, n)[j] as number,
    );
  }

  /** Counts: [underflow, bins…, overflow] over meta.range. */
  histogram(layer: number, neuron: number): number[] {
    return Array.from(this.row('histogram', layer, neuron));
  }

  top(layer: number, neuron: number): { value: number; position: number }[] {
    const values = this.row('topValues', layer, neuron);
    const positions = this.row('topPositions', layer, neuron);
    return Array.from(values, (value, j) => ({ value, position: positions[j] as number })).filter(
      (e) => e.position >= 0,
    );
  }

  tokenRanks(layer: number, neuron: number): { top: TokenRank[]; bottom: TokenRank[] } {
    const read = (prefix: string) => {
      const ids = this.row(`${prefix}Token`, layer, neuron);
      const means = this.row(`${prefix}Mean`, layer, neuron);
      const counts = this.row(`${prefix}Count`, layer, neuron);
      return Array.from(ids, (token, j) => ({
        token,
        mean: means[j] as number,
        count: counts[j] as number,
      })).filter((r) => r.token >= 0);
    };
    return { top: read('rankTop'), bottom: read('rankBottom') };
  }
}

export function decodeSweep(files: {
  'neurons.safetensors': Uint8Array | ArrayBuffer;
  'neurons.json': string;
}): SavedSweep {
  const meta = JSON.parse(files['neurons.json']) as SweepMeta;
  if (meta.version !== NEURON_STORE_VERSION)
    throw new RangeError(`neurons.json: version ${meta.version} is not supported`);
  return new SavedSweep(meta, decodeSafetensors(files['neurons.safetensors']).tensors);
}
