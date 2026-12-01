/**
 * Checkpoints (spec §7.5, .notes/decisions.md D-8): everything needed to use a
 * trained model, or to continue its training exactly where it stopped.
 *
 *   model.safetensors       parameters by their D-6 names (enough for inference)
 *   tokenizer.json          the tokenizer (enough to turn text into ids and back)
 *   optimizer.safetensors   AdamW moments "m.<name>" / "v.<name>" (training only)
 *   meta.json               model config and dtype, training config, step, tokens
 *                           seen, training time, batch sampler RNG state, AdamW
 *                           step count, dataset manifest hash, git commit, last metrics
 *
 * Resuming restores the weights, the AdamW moments and step count, the step
 * (and so the learning-rate schedule position) and the sampler's RNG state, so
 * the resumed run draws the same batches and computes the same numbers as an
 * uninterrupted one: the final weights are bit-identical (tests/io/checkpoint.test.ts).
 *
 * Pure: bytes and strings in and out. Writing directories lives in
 * src/node/fs-checkpoint.ts; the browser can fetch the files.
 */
import { type ModelConfig, validateConfig } from '../model/config';
import { GPT } from '../model/gpt';
import { type DType, Tensor } from '../tensor/tensor';
import {
  fromJSON,
  parseTokenizerJSON,
  stringifyTokenizerJSON,
  toJSON,
} from '../tokenizer/serialize';
import type { Tokenizer } from '../tokenizer/tokenizer';
import type { BatchSamplerState } from '../training/batching';
import type { EvalRecord, TrainStepRecord } from '../training/metrics';
import type { TrainConfig, Trainer } from '../training/trainer';
import { decodeSafetensors, encodeSafetensors } from './safetensors';

export const CHECKPOINT_FORMAT = 'tinygpt-checkpoint';
export const CHECKPOINT_VERSION = 1;

export const CHECKPOINT_FILES = {
  meta: 'meta.json',
  model: 'model.safetensors',
  optimizer: 'optimizer.safetensors',
  tokenizer: 'tokenizer.json',
} as const;

export interface CheckpointMeta {
  format: typeof CHECKPOINT_FORMAT;
  version: number;
  createdAt: string;
  run?: string;
  model: { config: ModelConfig; dtype: DType; params: number };
  /** Present when the checkpoint was saved during training. */
  training?: {
    config: TrainConfig;
    step: number;
    tokensSeen: number;
    elapsedMs: number;
    /** AdamW's own step count (bias correction); equals `step`. */
    optimizerStep: number;
    sampler: BatchSamplerState;
    lastTrain?: TrainStepRecord;
    lastEval?: EvalRecord;
  };
  data?: { dir?: string; manifestHash: string };
  git?: { sha: string | null; dirty: boolean };
}

/** The files of one checkpoint, by file name. */
export type CheckpointFiles = {
  'meta.json': string;
  'model.safetensors': Uint8Array;
  'optimizer.safetensors'?: Uint8Array;
  'tokenizer.json'?: string;
};

export interface EncodeCheckpointOptions {
  /** Save the training state too (optimizer, step, sampler); omit for weights only. */
  trainer?: Trainer;
  tokenizer?: Tokenizer;
  run?: string;
  data?: CheckpointMeta['data'];
  git?: CheckpointMeta['git'];
  createdAt?: string;
}

export class CheckpointError extends Error {
  override name = 'CheckpointError';
}

export function encodeCheckpoint(
  model: GPT,
  options: EncodeCheckpointOptions = {},
): CheckpointFiles {
  const { trainer, tokenizer, run, data, git, createdAt = new Date().toISOString() } = options;
  if (trainer && trainer.model !== model) {
    throw new CheckpointError('encodeCheckpoint: the trainer trains a different model');
  }
  const weights = model.stateDict();
  const meta: CheckpointMeta = {
    format: CHECKPOINT_FORMAT,
    version: CHECKPOINT_VERSION,
    createdAt,
    ...(run !== undefined ? { run } : {}),
    model: { config: { ...model.config }, dtype: model.wte.dtype, params: model.paramCount() },
  };
  const files: CheckpointFiles = {
    'meta.json': '',
    'model.safetensors': encodeSafetensors(weights, { format: CHECKPOINT_FORMAT }),
  };

  if (trainer) {
    const state = trainer.getState();
    const moments: Record<string, Tensor> = {};
    const params = trainer.optimizer.params;
    for (const [kind, arrays] of [
      ['m', state.optimizer.m],
      ['v', state.optimizer.v],
    ] as const) {
      params.forEach((p, i) => {
        moments[`${kind}.${paramName(p)}`] = new Tensor(arrays[i] as Tensor['data'], p.shape);
      });
    }
    files['optimizer.safetensors'] = encodeSafetensors(moments, {
      format: CHECKPOINT_FORMAT,
      step: String(state.optimizer.step),
    });
    meta.training = {
      config: { ...trainer.config },
      step: state.step,
      tokensSeen: state.tokensSeen,
      elapsedMs: state.elapsedMs,
      optimizerStep: state.optimizer.step,
      sampler: state.sampler,
      ...(trainer.lastTrain ? { lastTrain: trainer.lastTrain } : {}),
      ...(trainer.lastEval ? { lastEval: trainer.lastEval } : {}),
    };
  }
  if (data) meta.data = { ...data };
  if (git) meta.git = { ...git };
  files['meta.json'] = stringifyMeta(meta);
  if (tokenizer) files['tokenizer.json'] = stringifyTokenizerJSON(toJSON(tokenizer));
  return files;
}

export interface DecodedCheckpoint {
  meta: CheckpointMeta;
  weights: Record<string, Tensor>;
  /** AdamW moments by parameter name, if the optimizer file was read. */
  optimizer?: { m: Record<string, Tensor>; v: Record<string, Tensor> };
  tokenizer?: Tokenizer;
}

/** Parse checkpoint files. Only meta.json and model.safetensors are required. */
export function decodeCheckpoint(files: {
  'meta.json': string;
  'model.safetensors': Uint8Array | ArrayBuffer;
  'optimizer.safetensors'?: Uint8Array | ArrayBuffer | undefined;
  'tokenizer.json'?: string | undefined;
}): DecodedCheckpoint {
  const meta = parseMeta(files['meta.json']);
  const result: DecodedCheckpoint = {
    meta,
    weights: decodeSafetensors(files['model.safetensors']).tensors,
  };
  const opt = files['optimizer.safetensors'];
  if (opt) {
    const m: Record<string, Tensor> = {};
    const v: Record<string, Tensor> = {};
    for (const [name, t] of Object.entries(decodeSafetensors(opt).tensors)) {
      if (name.startsWith('m.')) m[name.slice(2)] = t;
      else if (name.startsWith('v.')) v[name.slice(2)] = t;
      else throw new CheckpointError(`optimizer.safetensors: unexpected tensor "${name}"`);
    }
    result.optimizer = { m, v };
  }
  const tok = files['tokenizer.json'];
  if (tok !== undefined) result.tokenizer = fromJSON(parseTokenizerJSON(JSON.parse(tok)));
  return result;
}

/** A model with the checkpoint's config, dtype and weights (for inference or analysis). */
export function modelFromCheckpoint(ckpt: DecodedCheckpoint): GPT {
  const model = new GPT(ckpt.meta.model.config, { dtype: ckpt.meta.model.dtype });
  model.loadStateDict(ckpt.weights);
  return model;
}

/**
 * Continue training from a checkpoint: load the weights into the trainer's
 * model, and restore the AdamW moments and step count, the step, tokens seen,
 * training time and the batch sampler's RNG state. The trainer must have been
 * built with the same model and training config as the saved run.
 */
export function restoreTrainer(trainer: Trainer, ckpt: DecodedCheckpoint): void {
  const { training } = ckpt.meta;
  if (!training) throw new CheckpointError('checkpoint has no training state (weights only)');
  if (!ckpt.optimizer) throw new CheckpointError('checkpoint has no optimizer.safetensors');
  const model = differences(trainer.model.config, ckpt.meta.model.config);
  if (model.length > 0) {
    throw new CheckpointError(`model config differs from the checkpoint (${model.join(', ')})`);
  }
  const train = differences(trainer.config, training.config);
  if (train.length > 0) {
    throw new CheckpointError(
      `training config differs from the checkpoint (${train.join(', ')}); ` +
        'resuming with other settings would not continue the same run',
    );
  }

  const params = trainer.optimizer.params;
  const moments = (kind: 'm' | 'v') =>
    params.map((p) => {
      const t = ckpt.optimizer?.[kind][paramName(p)];
      if (!t) throw new CheckpointError(`optimizer state has no "${kind}.${paramName(p)}"`);
      if (t.numel !== p.numel) {
        throw new CheckpointError(`optimizer state "${kind}.${paramName(p)}" has the wrong size`);
      }
      return t.data;
    });
  const m = moments('m');
  const v = moments('v');
  if (
    Object.keys(ckpt.optimizer.m).length !== params.length ||
    Object.keys(ckpt.optimizer.v).length !== params.length
  ) {
    throw new CheckpointError('optimizer state has entries for parameters the model lacks');
  }

  trainer.model.loadStateDict(ckpt.weights);
  trainer.setState({
    step: training.step,
    tokensSeen: training.tokensSeen,
    elapsedMs: training.elapsedMs,
    optimizer: { step: training.optimizerStep, m, v },
    sampler: training.sampler,
  });
  trainer.lastTrain = training.lastTrain;
  trainer.lastEval = training.lastEval;
}

/** Keys whose values differ between two flat config objects. */
function differences(a: object, b: object): string[] {
  const x = a as Record<string, unknown>;
  const y = b as Record<string, unknown>;
  return [...new Set([...Object.keys(x), ...Object.keys(y)])].filter((k) => x[k] !== y[k]);
}

function paramName(p: Tensor): string {
  if (!p.name) throw new CheckpointError('every optimized parameter needs a name');
  return p.name;
}

/** JSON with Infinity written as "Infinity" (e.g. evalBatches = all). */
function stringifyMeta(value: unknown): string {
  return `${JSON.stringify(value, (_, v) => (v === Number.POSITIVE_INFINITY ? 'Infinity' : v), 2)}\n`;
}

function parseMeta(text: string): CheckpointMeta {
  let meta: CheckpointMeta;
  try {
    meta = JSON.parse(text) as CheckpointMeta;
  } catch (e) {
    throw new CheckpointError(`meta.json is not valid JSON (${(e as Error).message})`);
  }
  if (meta?.format !== CHECKPOINT_FORMAT) {
    throw new CheckpointError(`meta.json: not a ${CHECKPOINT_FORMAT} (format ${meta?.format})`);
  }
  if (meta.version !== CHECKPOINT_VERSION) {
    throw new CheckpointError(
      `meta.json: version ${meta.version} is not supported (expected ${CHECKPOINT_VERSION})`,
    );
  }
  validateConfig(meta.model.config);
  const train = meta.training?.config;
  if (train && (train.evalBatches as unknown) === 'Infinity') {
    train.evalBatches = Number.POSITIVE_INFINITY;
  }
  return meta;
}
