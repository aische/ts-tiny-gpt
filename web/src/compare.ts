/**
 * Comparing training runs (issue 904): curves on a common x-axis, losses in
 * nats per token or bits per byte, a config diff and final metrics. Pure
 * functions over a run's config.json, metrics.jsonl and its dataset's
 * validation split, so they can be tested without a browser.
 *
 * Bits per byte: a token is a different amount of text under different
 * vocabularies, so loss per token can't be compared across them. Dividing by
 * the UTF-8 bytes of the text the loss was measured on can:
 *   bits per byte = nats per token / ln 2 × tokens / bytes.
 * The trainer evaluates the targets val[1 … valTokens] (src/training/batching.ts,
 * `evalBatches`), so each evaluation is converted with the bytes of exactly
 * those tokens. Special tokens (<|endoftext|>) count as 0 bytes.
 */
import { estimateFlops, type ModelConfig } from '../../src/model/config';
import type { Tokenizer } from '../../src/tokenizer/tokenizer';
import type { EvalRecord, TrainStepRecord } from '../../src/training/metrics';
import { movingAverage, type Point } from './metrics';

export type Axis = 'steps' | 'tokens' | 'time' | 'flops';
export type Unit = 'nats' | 'bpb';

/** The parts of runs/<run>/config.json (scripts/train.ts) used here. */
export interface RunConfig {
  run: string;
  createdAt?: string;
  model: { preset?: string; seed?: string; config: ModelConfig; params: number };
  train: {
    steps: number;
    batchSize: number;
    seqLen: number;
    gradAccumSteps?: number;
    evalBatches: number | string | null;
  } & Record<string, unknown>;
  data: { dir: string; manifestHash: string; trainTokens: number; valTokens: number };
  runtime?: { backend?: string } & Record<string, unknown>;
  resumes?: { step: number }[];
}

/** The parts of a prepared dataset's manifest.json that decide its validation text. */
export interface DatasetManifest {
  source: { sha256: string };
  cleaning: Record<string, unknown>;
  split: Record<string, unknown>;
}

export interface LoadedRun {
  config: RunConfig;
  train: TrainStepRecord[];
  evals: EvalRecord[];
  /** UTF-8 bytes of the run's validation split; null if the dataset isn't available. */
  bytes: ValBytes | null;
}

/** UTF-8 bytes of the validation tokens, as prefix sums: any span's size in O(1). */
export class ValBytes {
  private readonly prefix: Float64Array;

  constructor(val: ArrayLike<number>, tokenizer: Tokenizer) {
    const special = new Set(Object.values(tokenizer.specialTokens));
    const size = new Float64Array(tokenizer.vocabSize);
    for (let id = 0; id < tokenizer.vocabSize; id++)
      size[id] = special.has(id) ? 0 : tokenizer.tokenBytes(id).length;
    this.prefix = new Float64Array(val.length + 1);
    for (let i = 0; i < val.length; i++)
      this.prefix[i + 1] = (this.prefix[i] as number) + (size[val[i] as number] as number);
  }

  get tokens(): number {
    return this.prefix.length - 1;
  }

  /** Bytes of the whole split. */
  get total(): number {
    return this.prefix[this.prefix.length - 1] as number;
  }

  /** Bytes of the targets of an evaluation over `n` tokens: val[1 … n]. */
  targets(n: number): number {
    const end = Math.min(n + 1, this.tokens);
    return (this.prefix[end] as number) - (this.prefix[1] as number);
  }
}

/** Parse metrics.jsonl text (complete lines only). */
export function parseMetrics(text: string): { train: TrainStepRecord[]; evals: EvalRecord[] } {
  const train: TrainStepRecord[] = [];
  const evals: EvalRecord[] = [];
  for (const line of text.split('\n')) {
    if (line.trim() === '') continue;
    let r: TrainStepRecord | EvalRecord;
    try {
      r = JSON.parse(line);
    } catch {
      continue; // a line being written right now
    }
    if (r.type === 'train') train.push(r);
    else if (r.type === 'eval') evals.push(r);
  }
  return { train, evals };
}

/** Training FLOPs per token trained on (forward + backward, 3 × forward; see estimateFlops). */
export function flopsPerToken(config: RunConfig): number {
  const { batchSize: B, seqLen: T } = config.train;
  return estimateFlops(config.model.config, B, T).trainingStep / (B * T);
}

const LN2 = Math.log(2);

/** An evaluation's loss in the chosen unit, or null if bits per byte can't be computed. */
export function evalLoss(e: EvalRecord, unit: Unit, bytes: ValBytes | null): number | null {
  if (unit === 'nats') return e.valLoss;
  if (!bytes) return null;
  const b = bytes.targets(e.valTokens);
  return b > 0 ? (e.valLoss / LN2) * (e.valTokens / b) : null;
}

/**
 * Training loss is measured on random training windows, whose bytes aren't
 * known here; in bits per byte it is converted with the validation split's
 * bytes per token (an approximation, said so in the UI).
 */
export function trainLoss(loss: number, unit: Unit, bytes: ValBytes | null): number | null {
  if (unit === 'nats') return loss;
  if (!bytes || bytes.total === 0) return null;
  return (loss / LN2) * (bytes.tokens / bytes.total);
}

/** The x value of a training step on the chosen axis (time in seconds of training). */
function xOf(axis: Axis, step: number, at: TrainStepRecord | undefined, perToken: number): number {
  const tokens = at?.tokensSeen ?? 0;
  if (axis === 'steps') return step;
  if (axis === 'tokens') return tokens;
  if (axis === 'time') return (at?.elapsedMs ?? 0) / 1000;
  return tokens * perToken;
}

/** A run's validation curve and smoothed training curve on one axis, in one unit. */
export function runCurves(
  run: LoadedRun,
  axis: Axis,
  unit: Unit,
  smooth = 25,
): { val: Point[]; train: Point[] } {
  const perToken = flopsPerToken(run.config);
  const byStep = new Map(run.train.map((r) => [r.step, r]));
  const val: Point[] = [];
  for (const e of run.evals) {
    const y = evalLoss(e, unit, run.bytes);
    if (y === null) continue;
    val.push({ x: xOf(axis, e.step, byStep.get(e.step), perToken), y });
  }
  const raw: Point[] = [];
  for (const r of run.train) {
    const y = trainLoss(r.trainLoss, unit, run.bytes);
    if (y !== null) raw.push({ x: xOf(axis, r.step, r, perToken), y });
  }
  return { val, train: movingAverage(raw, smooth) };
}

export interface RunSummary {
  run: string;
  vocab: number;
  params: number;
  steps: number;
  totalSteps: number;
  finished: boolean;
  tokensSeen: number;
  trainingSeconds: number;
  tokensPerSec: number;
  flops: number;
  /** The last evaluation. */
  last: { step: number; nats: number; bpb: number | null; valTokens: number } | null;
  /** The evaluation with the lowest loss (in nats; the same one in bits per byte, since a run's bytes per token is fixed). */
  best: { step: number; nats: number; bpb: number | null } | null;
  /** UTF-8 bytes per validation token (null without the dataset). */
  bytesPerToken: number | null;
}

export function summarize(run: LoadedRun): RunSummary {
  const lastTrain = run.train.at(-1);
  const tokensSeen = lastTrain?.tokensSeen ?? 0;
  const seconds = (lastTrain?.elapsedMs ?? 0) / 1000;
  const lastEval = run.evals.at(-1);
  const bestEval = run.evals.reduce<EvalRecord | null>(
    (b, e) => (!b || e.valLoss < b.valLoss ? e : b),
    null,
  );
  const steps = lastTrain?.step ?? 0;
  return {
    run: run.config.run,
    vocab: run.config.model.config.vocabSize,
    params: run.config.model.params,
    steps,
    totalSteps: run.config.train.steps,
    finished: steps >= run.config.train.steps,
    tokensSeen,
    trainingSeconds: seconds,
    tokensPerSec: seconds > 0 ? tokensSeen / seconds : 0,
    flops: tokensSeen * flopsPerToken(run.config),
    last: lastEval
      ? {
          step: lastEval.step,
          nats: lastEval.valLoss,
          bpb: evalLoss(lastEval, 'bpb', run.bytes),
          valTokens: lastEval.valTokens,
        }
      : null,
    best: bestEval
      ? {
          step: bestEval.step,
          nats: bestEval.valLoss,
          bpb: evalLoss(bestEval, 'bpb', run.bytes),
        }
      : null,
    bytesPerToken: run.bytes && run.bytes.tokens > 0 ? run.bytes.total / run.bytes.tokens : null,
  };
}

/** A run's configuration as flat "section.key" → text, for the diff table. */
export function flattenConfig(c: RunConfig): Record<string, string> {
  const out: Record<string, string> = {};
  const put = (prefix: string, obj: Record<string, unknown> | undefined) => {
    for (const [k, v] of Object.entries(obj ?? {}))
      if (v === null || typeof v !== 'object') out[`${prefix}.${k}`] = String(v);
  };
  put('model', c.model.config as unknown as Record<string, unknown>);
  out['model.params'] = c.model.params.toLocaleString('en');
  if (c.model.preset) out['model.preset'] = c.model.preset;
  if (c.model.seed) out['model.seed'] = c.model.seed;
  out['data.dir'] = c.data.dir;
  out['data.trainTokens'] = c.data.trainTokens.toLocaleString('en');
  out['data.valTokens'] = c.data.valTokens.toLocaleString('en');
  put('train', c.train);
  if (c.runtime?.backend) out['runtime.backend'] = c.runtime.backend;
  out.resumes = String(c.resumes?.length ?? 0);
  return out;
}

export interface DiffRow {
  key: string;
  /** One value per run; '–' where a run doesn't have the key. */
  values: string[];
  differs: boolean;
}

/** Every config key of the runs, with whether its value differs between them. */
export function configDiff(configs: RunConfig[]): DiffRow[] {
  const flat = configs.map(flattenConfig);
  const keys: string[] = [];
  for (const f of flat) for (const k of Object.keys(f)) if (!keys.includes(k)) keys.push(k);
  return keys.map((key) => {
    const values = flat.map((f) => f[key] ?? '–');
    return { key, values, differs: new Set(values).size > 1 };
  });
}

/** What decides a dataset's validation text: source file, cleaning and split. */
export function validationTextKey(m: DatasetManifest): string {
  return JSON.stringify({ source: m.source.sha256, cleaning: m.cleaning, split: m.split });
}

export interface UnitChoice {
  unit: Unit;
  /** Why the default is what it is (shown under the unit switch); null when there's nothing to explain. */
  reason: string | null;
}

/**
 * Bits per byte by default as soon as tokens mean different amounts of text:
 * different vocabulary sizes, or tokenizers trained on different datasets.
 */
export function defaultUnit(configs: RunConfig[]): UnitChoice {
  const vocabs = [...new Set(configs.map((c) => c.model.config.vocabSize))].sort((a, b) => a - b);
  const dirs = new Set(configs.map((c) => c.data.dir));
  if (vocabs.length > 1)
    return {
      unit: 'bpb',
      reason: `These runs use different vocabularies (${vocabs.map((v) => v.toLocaleString('en')).join(', ')} tokens), so one token is a different amount of text and loss per token isn't comparable. Bits per byte measures loss per UTF-8 byte of the same text instead.`,
    };
  if (dirs.size > 1)
    return {
      unit: 'bpb',
      reason:
        "These runs use different datasets, whose tokenizers split text differently even at the same vocabulary size, so loss per token isn't comparable. Bits per byte measures loss per UTF-8 byte of text instead.",
    };
  return { unit: 'nats', reason: null };
}

/** Axis labels and tick formats. */
export const AXES: Record<Axis, { label: string; tick: (v: number) => string }> = {
  steps: { label: 'steps', tick: (v) => v.toLocaleString('en') },
  tokens: { label: 'tokens', tick: (v) => si(v) },
  time: { label: 'training time', tick: (v) => duration(v) },
  flops: { label: 'training FLOPs', tick: (v) => si(v) },
};

/** 2 significant digits with an SI suffix: 0, 500k, 1.3M, 35T. */
export function si(v: number): string {
  if (v === 0) return '0';
  const units: [number, string][] = [
    [1e15, 'P'],
    [1e12, 'T'],
    [1e9, 'G'],
    [1e6, 'M'],
    [1e3, 'k'],
  ];
  for (const [div, unit] of units)
    if (Math.abs(v) >= div) return `${Number((v / div).toPrecision(2))}${unit}`;
  return String(Number(v.toPrecision(2)));
}

/** Seconds as "45 s", "12 min", "1 h 05". */
export function duration(seconds: number): string {
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min`;
  return `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, '0')}`;
}
