/**
 * What the model worker can do (issue 702). Plain logic on top of the core
 * (src/), with no DOM or worker APIs, so it's tested in Node
 * (tests/web/model-service.test.ts); model.worker.ts only wires it to messages.
 *
 * Arguments and results must survive structured cloning (postMessage), so
 * site selections are names or regex sources instead of functions.
 */
import { type GenerationResult, generate } from '../../../src/inference/generate';
import { distribution } from '../../../src/inference/sampling';
import { type HeadSummary, headSummaries } from '../../../src/interp/attention';
import {
  type AblationProbeConfig,
  type AblationProbeResult,
  ablationProbe,
  type SimilarityProbeConfig,
  type SimilarityProbeResult,
  type SteeringProbeConfig,
  type SteeringProbeResult,
  similarityProbe,
  steeringProbe,
} from '../../../src/interp/lab';
import { type ConceptScore, conceptScore } from '../../../src/interp/neurons';
import { pca } from '../../../src/interp/pca';
import {
  type ActivationRecord,
  allSites,
  type RecordedInput,
  record,
} from '../../../src/interp/recorder';
import { decodeCheckpoint, modelFromCheckpoint } from '../../../src/io/checkpoint';
import type { ModelConfig } from '../../../src/model/config';
import type { GPT } from '../../../src/model/gpt';
import type { Tokenizer } from '../../../src/tokenizer/tokenizer';

export interface ParamInfo {
  name: string;
  shape: number[];
  numel: number;
}

export interface ModelInfo {
  path: string;
  config: ModelConfig;
  dtype: 'f32' | 'f64';
  params: number;
  paramTable: ParamInfo[];
  /** Training step and last validation loss, if the checkpoint was saved during training. */
  step: number | null;
  valLoss: number | null;
  /** Step of that evaluation (the last one before the checkpoint). */
  valStep: number | null;
  run: string | null;
  /** The prepared dataset the checkpoint was trained on (data/prepared/<name>), if recorded. */
  dataDir: string | null;
  hookSites: string[];
  loadMs: number;
  /** The matmul numerics the worker runs ('wasm-simd' or 'cpu'), set by model.worker.ts (902). */
  numerics?: 'cpu' | 'wasm-simd';
}

/** Fetches one file of a checkpoint directory, as text or bytes. */
export type FetchFile = (file: string, as: 'text' | 'bytes') => Promise<string | ArrayBuffer>;

/** Fetches a split's token ids (train.bin | val.bin) of a prepared dataset, by its name. */
export type FetchData = (dataset: string, file: 'train.bin' | 'val.bin') => Promise<ArrayBuffer>;

export interface WireGenerateOptions {
  maxNewTokens: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  seed?: number;
  stopAtEot?: boolean;
  alternatives?: number;
}

export interface WireRecordOptions {
  /** Site names, or `{ regex }` patterns matched against site names. */
  sites: (string | { regex: string })[];
  positions?: 'all' | 'last' | number[];
  heads?: number[];
  maxBytes?: number;
}

/** One generated token as the UI shows it: its text, probability and the alternatives. */
export interface TokenEvent {
  /** Text completed by this token (empty while a character is still incomplete). */
  delta: string;
  id: number;
  /** The token on its own (bytes that aren't valid UTF-8 alone show as U+FFFD). */
  token: string;
  /** The model's probability for it (temperature 1, no filtering). */
  prob: number;
  alternatives: { token: string; prob: number }[];
}

export interface EmbeddingProjection {
  /** Coordinates of every token on the first two principal components. */
  x: Float32Array;
  y: Float32Array;
  tokens: string[];
  /** Fraction of the embedding variance along each component. */
  explained: [number, number];
}

export interface WeightStats {
  name: string;
  shape: number[];
  mean: number;
  std: number;
  min: number;
  max: number;
  /** Histogram counts over [min, max] in equal bins. */
  counts: number[];
}

export interface RecordResult {
  checkpoint: string | null;
  inputs: RecordedInput[];
  records: ActivationRecord[];
}

export class ModelService {
  private model: GPT | null = null;
  private tokenizer: Tokenizer | null = null;
  private path: string | null = null;
  private dataDir: string | null = null;
  private readonly splits = new Map<string, Uint16Array>();

  constructor(private readonly fetchData?: FetchData) {}

  /** Load a checkpoint (weights and tokenizer only; the optimizer state isn't needed). */
  async load(path: string, fetchFile: FetchFile): Promise<ModelInfo> {
    const t0 = performance.now();
    const [meta, weights, tokenizer] = await Promise.all([
      fetchFile('meta.json', 'text') as Promise<string>,
      fetchFile('model.safetensors', 'bytes') as Promise<ArrayBuffer>,
      fetchFile('tokenizer.json', 'text') as Promise<string>,
    ]);
    const ckpt = decodeCheckpoint({
      'meta.json': meta,
      'model.safetensors': weights,
      'tokenizer.json': tokenizer,
    });
    if (!ckpt.tokenizer) throw new Error(`${path} has no tokenizer`);
    this.model = modelFromCheckpoint(ckpt);
    this.tokenizer = ckpt.tokenizer;
    this.path = path;
    this.dataDir = ckpt.meta.data?.dir ?? null;
    const model = this.model;
    return {
      path,
      config: { ...model.config },
      dtype: model.wte.dtype,
      params: model.paramCount(),
      paramTable: [...model.namedParameters()].map(([name, t]) => ({
        name,
        shape: [...t.shape],
        numel: t.numel,
      })),
      step: ckpt.meta.training?.step ?? null,
      valLoss: ckpt.meta.training?.lastEval?.valLoss ?? null,
      valStep: ckpt.meta.training?.lastEval?.step ?? null,
      run: ckpt.meta.run ?? null,
      dataDir: this.dataDir,
      hookSites: allSites(model.config),
      loadMs: performance.now() - t0,
    };
  }

  private loaded(): { model: GPT; tokenizer: Tokenizer } {
    if (!this.model || !this.tokenizer) throw new Error('no checkpoint loaded');
    return { model: this.model, tokenizer: this.tokenizer };
  }

  tokenize(text: string): { ids: number[]; strings: string[] } {
    const { tokenizer } = this.loaded();
    const ids = tokenizer.encode(text);
    return { ids, strings: ids.map((id) => tokenizer.decode([id])) };
  }

  /** The k most likely next tokens after `text`. */
  nextTokens(text: string, k = 10): { id: number; token: string; prob: number }[] {
    const { model, tokenizer } = this.loaded();
    const ids = tokenizer.encode(text).slice(-model.config.nCtx);
    if (ids.length === 0) throw new Error('empty text');
    const p = distribution(model.predictNext(ids));
    return [...p.keys()]
      .sort((a, b) => (p[b] as number) - (p[a] as number) || a - b)
      .slice(0, k)
      .map((id) => ({ id, token: tokenizer.decode([id]), prob: p[id] as number }));
  }

  generate(
    prompt: string,
    options: WireGenerateOptions,
    onToken?: (event: TokenEvent) => void,
  ): GenerationResult {
    const { model, tokenizer } = this.loaded();
    const show = (id: number) => tokenizer.decode([id]);
    return generate(model, tokenizer, prompt, {
      ...options,
      ...(onToken
        ? {
            onToken: (delta, step) =>
              onToken({
                delta,
                id: step.id,
                token: show(step.id),
                prob: step.prob,
                alternatives: step.alternatives.map((a) => ({ token: show(a.id), prob: a.prob })),
              }),
          }
        : {}),
    });
  }

  /** The token embeddings (rows of wte) projected onto their first two principal components. */
  embeddingPca(): EmbeddingProjection {
    const { model, tokenizer } = this.loaded();
    const [V, d] = model.wte.shape as [number, number];
    const r = pca(model.wte.data, V, d, 2);
    const x = new Float32Array(V);
    const y = new Float32Array(V);
    for (let i = 0; i < V; i++) {
      x[i] = r.projections[2 * i] as number;
      y[i] = r.projections[2 * i + 1] as number;
    }
    return {
      x,
      y,
      tokens: Array.from({ length: V }, (_, id) => tokenizer.decode([id])),
      explained: [
        (r.variances[0] as number) / r.totalVariance,
        (r.variances[1] as number) / r.totalVariance,
      ],
    };
  }

  /** Summary statistics and a histogram of one parameter tensor. */
  weightStats(name: string, bins = 40): WeightStats {
    const { model } = this.loaded();
    const t = [...model.namedParameters()].find(([n]) => n === name)?.[1];
    if (!t) throw new Error(`no parameter "${name}"`);
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    let sum = 0;
    for (const v of t.data) {
      min = Math.min(min, v);
      max = Math.max(max, v);
      sum += v;
    }
    const mean = sum / t.numel;
    let sq = 0;
    for (const v of t.data) sq += (v - mean) ** 2;
    const counts = new Array<number>(bins).fill(0);
    const width = (max - min) / bins || 1;
    for (const v of t.data) {
      const b = Math.min(bins - 1, Math.floor((v - min) / width));
      counts[b] = (counts[b] as number) + 1;
    }
    return { name, shape: [...t.shape], mean, std: Math.sqrt(sq / t.numel), min, max, counts };
  }

  /** Per-head attention summaries over a batch of texts (each at most nCtx tokens). */
  headSummaries(texts: string[]): HeadSummary[] {
    const { model, tokenizer } = this.loaded();
    return headSummaries(record(model, tokenizer, texts, { sites: /attn\.hook_pattern$/ }).records);
  }

  /** Does a neuron respond more to one group of texts than the other? (705) */
  conceptScore(
    layer: number,
    neuron: number,
    positives: string[],
    negatives: string[],
    options: { statistic?: 'max' | 'mean'; permutations?: number } = {},
  ): ConceptScore {
    const { model, tokenizer } = this.loaded();
    return conceptScore(model, tokenizer, layer, neuron, positives, negatives, options);
  }

  /** Token ids of a split of the checkpoint's dataset (fetched once, then cached). */
  private async split(name: 'train' | 'val'): Promise<Uint16Array> {
    if (!this.dataDir) throw new Error(`${this.path} does not name the dataset it was trained on`);
    if (!this.fetchData) throw new Error('this model service cannot fetch datasets');
    const dataset = this.dataDir.split('/').pop() as string;
    const key = `${dataset}/${name}`;
    let tokens = this.splits.get(key);
    if (!tokens) {
      tokens = new Uint16Array(await this.fetchData(dataset, `${name}.bin`));
      this.splits.set(key, tokens);
    }
    return tokens;
  }

  // The Experiment Lab (805): the same functions `pnpm exp rerun` runs for a saved record.

  async ablationProbe(config: AblationProbeConfig): Promise<AblationProbeResult> {
    const { model, tokenizer } = this.loaded();
    const val = config.mode === 'mean' ? await this.split('val') : new Uint16Array(0);
    return ablationProbe(model, tokenizer, val, config);
  }

  steeringProbe(config: SteeringProbeConfig): SteeringProbeResult {
    const { model, tokenizer } = this.loaded();
    return steeringProbe(model, tokenizer, config);
  }

  async similarityProbe(config: SimilarityProbeConfig): Promise<SimilarityProbeResult> {
    const { model, tokenizer } = this.loaded();
    return similarityProbe(model, tokenizer, await this.split('train'), config);
  }

  record(texts: string[], options: WireRecordOptions): RecordResult {
    const { model, tokenizer } = this.loaded();
    const sites = options.sites.map((s) => (typeof s === 'string' ? s : new RegExp(s.regex)));
    const store = record(model, tokenizer, texts, {
      sites,
      ...(options.positions ? { positions: options.positions } : {}),
      ...(options.heads ? { heads: options.heads } : {}),
      ...(options.maxBytes ? { maxBytes: options.maxBytes } : {}),
      ...(this.path ? { checkpoint: this.path } : {}),
    });
    return { checkpoint: store.checkpoint, inputs: store.inputs, records: store.records };
  }
}

/** The service's methods as the worker exposes them (`load` takes only the path there). */
export interface WorkerApi {
  load(path: string): ModelInfo;
  tokenize(text: string): ReturnType<ModelService['tokenize']>;
  nextTokens(text: string, k?: number): ReturnType<ModelService['nextTokens']>;
  generate(prompt: string, options: WireGenerateOptions): GenerationResult;
  record(texts: string[], options: WireRecordOptions): RecordResult;
  embeddingPca(): EmbeddingProjection;
  weightStats(name: string, bins?: number): WeightStats;
  headSummaries(texts: string[]): HeadSummary[];
  ablationProbe(config: AblationProbeConfig): AblationProbeResult;
  steeringProbe(config: SteeringProbeConfig): SteeringProbeResult;
  similarityProbe(config: SimilarityProbeConfig): SimilarityProbeResult;
  conceptScore(
    layer: number,
    neuron: number,
    positives: string[],
    negatives: string[],
    options?: { statistic?: 'max' | 'mean'; permutations?: number },
  ): ConceptScore;
}

export type WorkerRequest = {
  [M in keyof WorkerApi]: { id: number; method: M; args: Parameters<WorkerApi[M]> };
}[keyof WorkerApi];

export type WorkerMessage =
  | { id: number; ok: true; result: unknown }
  | { id: number; ok: false; error: string }
  | { id: number; event: 'token'; token: TokenEvent };
