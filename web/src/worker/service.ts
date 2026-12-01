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
  hookSites: string[];
  loadMs: number;
}

/** Fetches one file of a checkpoint directory, as text or bytes. */
export type FetchFile = (file: string, as: 'text' | 'bytes') => Promise<string | ArrayBuffer>;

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

export interface RecordResult {
  checkpoint: string | null;
  inputs: RecordedInput[];
  records: ActivationRecord[];
}

export class ModelService {
  private model: GPT | null = null;
  private tokenizer: Tokenizer | null = null;
  private path: string | null = null;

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
    onToken?: (delta: string) => void,
  ): GenerationResult {
    const { model, tokenizer } = this.loaded();
    return generate(model, tokenizer, prompt, {
      ...options,
      ...(onToken ? { onToken: (delta: string) => onToken(delta) } : {}),
    });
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
}

export type WorkerRequest = {
  [M in keyof WorkerApi]: { id: number; method: M; args: Parameters<WorkerApi[M]> };
}[keyof WorkerApi];

export type WorkerMessage =
  | { id: number; ok: true; result: unknown }
  | { id: number; ok: false; error: string }
  | { id: number; event: 'token'; delta: string };
