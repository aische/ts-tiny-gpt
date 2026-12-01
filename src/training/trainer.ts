/**
 * The training loop (spec §7.3).
 *
 * One optimizer step:
 *   1. set the learning rate from the schedule (linear warmup, then cosine decay)
 *   2. zero the gradients
 *   3. draw a batch; for each of `gradAccumSteps` micro-batches, run forward and
 *      backward with the loss scaled by 1/k, so the summed gradients equal those
 *      of the whole batch's mean loss (accumulation fits big batches in less memory)
 *   4. clip the global gradient norm (recording it before clipping)
 *   5. AdamW step
 *
 * Every `evalEvery` steps (and at the start and end) the loss on validation
 * batches is measured without a graph. Every `ckptEvery` steps the checkpoint
 * callback runs (src/io/checkpoint.ts builds the files, issue 504).
 *
 * The trainer is pure: it reads no files and writes no files. Metrics go to
 * callbacks, and `getState`/`setState` let checkpoints capture everything
 * needed to continue a run exactly.
 */
import { backward, noGrad } from '../autograd/graph';
import type { GPT } from '../model/gpt';
import { defaultParamGroups } from '../nn/module';
import { AdamW, type AdamWState } from '../optim/adamw';
import { clipGradNorm, globalGradNorm } from '../optim/clip';
import { type LrSchedule, warmupCosine } from '../optim/schedule';
import { full, type Tensor } from '../tensor/tensor';
import { Rng } from '../util/rng';
import { BatchSampler, type BatchSamplerState, evalBatches } from './batching';
import { type EvalRecord, layerGradNorms, type TrainStepRecord } from './metrics';

export interface TrainConfig {
  /** Total optimizer steps. */
  steps: number;
  /** Sequences per optimizer step. */
  batchSize: number;
  /** Tokens per sequence (at most the model's context length). */
  seqLen: number;
  /** Split each batch into this many micro-batches (batchSize must be divisible by it). */
  gradAccumSteps: number;
  /** Peak learning rate. */
  lr: number;
  /** Final learning rate as a fraction of the peak. */
  minLrRatio: number;
  warmupSteps: number;
  /** AdamW weight decay for weight matrices (D-10). */
  weightDecay: number;
  /** Maximum global gradient norm; 0 disables clipping. */
  gradClip: number;
  /** Evaluate every this many steps. */
  evalEvery: number;
  /** Validation batches per evaluation (always the same ones); Infinity for the whole split. */
  evalBatches: number;
  /** Call the checkpoint callback every this many steps; 0 disables. */
  ckptEvery: number;
  /** Record per-layer gradient norms every this many steps; 0 disables. */
  layerStatsEvery: number;
  /** Seed for the batch order (the model has its own init seed). */
  seed: string | number;
}

export const DEFAULT_TRAIN_CONFIG: Readonly<TrainConfig> = Object.freeze({
  steps: 2000,
  batchSize: 16,
  seqLen: 128,
  gradAccumSteps: 1,
  lr: 3e-4,
  minLrRatio: 0.1,
  warmupSteps: 100,
  weightDecay: 0.1,
  gradClip: 1,
  evalEvery: 100,
  evalBatches: 4,
  ckptEvery: 500,
  layerStatsEvery: 50,
  seed: 1337,
});

export function validateTrainConfig(config: TrainConfig, nCtx: number): void {
  const positive = [
    'steps',
    'batchSize',
    'seqLen',
    'gradAccumSteps',
    'evalEvery',
    'evalBatches',
  ] as const;
  for (const key of positive) {
    const v = config[key];
    if (!(v >= 1) || (!Number.isInteger(v) && v !== Number.POSITIVE_INFINITY)) {
      throw new RangeError(`train config: ${key} must be a positive integer, got ${v}`);
    }
  }
  if (config.batchSize % config.gradAccumSteps !== 0) {
    throw new RangeError(
      `train config: batchSize ${config.batchSize} is not divisible by gradAccumSteps ${config.gradAccumSteps}`,
    );
  }
  if (config.seqLen > nCtx) {
    throw new RangeError(
      `train config: seqLen ${config.seqLen} exceeds the model's context length ${nCtx}`,
    );
  }
  if (!(config.lr > 0)) throw new RangeError(`train config: lr must be > 0, got ${config.lr}`);
  if (!(config.warmupSteps >= 0 && config.warmupSteps < config.steps)) {
    throw new RangeError(
      `train config: warmupSteps must be in [0, steps), got ${config.warmupSteps}`,
    );
  }
  for (const key of [
    'weightDecay',
    'gradClip',
    'ckptEvery',
    'layerStatsEvery',
    'minLrRatio',
  ] as const) {
    if (!(config[key] >= 0))
      throw new RangeError(`train config: ${key} must be >= 0, got ${config[key]}`);
  }
}

export interface TrainerCallbacks {
  onStep?: (record: TrainStepRecord) => void;
  onEval?: (record: EvalRecord) => void;
  /** Called every `ckptEvery` steps and when the run ends or is stopped. */
  onCheckpoint?: (trainer: Trainer, reason: 'interval' | 'end' | 'stopped') => void | Promise<void>;
}

/** Everything besides the weights that a checkpoint needs to continue exactly (issue 504). */
export interface TrainerState {
  step: number;
  tokensSeen: number;
  elapsedMs: number;
  optimizer: AdamWState;
  sampler: BatchSamplerState;
}

export class TrainingDivergedError extends Error {
  override name = 'TrainingDivergedError';
}

export class Trainer {
  readonly config: Readonly<TrainConfig>;
  readonly optimizer: AdamW;
  readonly schedule: LrSchedule;
  private readonly sampler: BatchSampler;
  private readonly params: Tensor[];
  /** Optimizer steps completed. */
  step = 0;
  tokensSeen = 0;
  elapsedMs = 0;
  /** The latest step and evaluation records (saved in checkpoints). */
  lastTrain: TrainStepRecord | undefined;
  lastEval: EvalRecord | undefined;
  private stopRequested = false;

  constructor(
    readonly model: GPT,
    private readonly data: { train: ArrayLike<number>; val: ArrayLike<number> },
    config: TrainConfig,
    private readonly callbacks: TrainerCallbacks = {},
  ) {
    validateTrainConfig(config, model.config.nCtx);
    this.config = Object.freeze({ ...config });
    this.params = model.parameters();
    this.optimizer = new AdamW(defaultParamGroups(model, config.weightDecay), { lr: config.lr });
    this.schedule = warmupCosine({
      peak: config.lr,
      warmupSteps: config.warmupSteps,
      totalSteps: config.steps,
      minRatio: config.minLrRatio,
    });
    this.sampler = new BatchSampler(data.train, {
      batchSize: config.batchSize,
      seqLen: config.seqLen,
      rng: new Rng(config.seed).fork('data'),
    });
  }

  /** Ask a running `run()` to stop after the current step (e.g. on Ctrl-C). */
  stop(): void {
    this.stopRequested = true;
  }

  /** One optimizer step. Throws TrainingDivergedError if the loss isn't finite. */
  trainStep(): TrainStepRecord {
    const { batchSize, seqLen: T, gradAccumSteps: k, gradClip, layerStatsEvery } = this.config;
    const t0 = performance.now();
    const lr = this.schedule(this.step);
    this.optimizer.setLr(lr);
    this.optimizer.zeroGrad();

    const batch = this.sampler.next();
    const rows = batchSize / k;
    let lossSum = 0;
    for (let m = 0; m < k; m++) {
      const slice = (a: Int32Array) => a.subarray(m * rows * T, (m + 1) * rows * T);
      const { loss } = this.model.forward(slice(batch.inputs), {
        B: rows,
        T,
        targets: slice(batch.targets),
      });
      const l = loss as Tensor;
      if (!Number.isFinite(l.item())) {
        throw new TrainingDivergedError(`loss became ${l.item()} at step ${this.step + 1}`);
      }
      lossSum += l.item();
      backward(l, { grad: full([], 1 / k, l.dtype) }); // ∂(loss/k): gradients sum to the batch mean's
    }

    const recordLayers = layerStatsEvery > 0 && (this.step + 1) % layerStatsEvery === 0;
    const layers = recordLayers ? layerGradNorms(this.model.namedParameters()) : undefined;
    const gradNorm =
      gradClip > 0 ? clipGradNorm(this.params, gradClip) : globalGradNorm(this.params);

    const before = this.params.map((p) => p.data.slice());
    this.optimizer.step();
    let paramSq = 0;
    let deltaSq = 0;
    this.params.forEach((p, i) => {
      const old = before[i] as Tensor['data'];
      for (let j = 0; j < p.numel; j++) {
        const v = p.data[j] as number;
        const d = v - (old[j] as number);
        paramSq += v * v;
        deltaSq += d * d;
      }
    });

    const stepMs = performance.now() - t0;
    this.step++;
    this.tokensSeen += batchSize * T;
    this.elapsedMs += stepMs;
    const record: TrainStepRecord = {
      type: 'train',
      step: this.step,
      lr,
      trainLoss: lossSum / k,
      gradNorm,
      clipped: gradClip > 0 && gradNorm > gradClip,
      paramNorm: Math.sqrt(paramSq),
      updateRatio: Math.sqrt(deltaSq) / Math.sqrt(paramSq),
      tokensSeen: this.tokensSeen,
      tokensPerSec: (batchSize * T) / (stepMs / 1000),
      stepMs,
      elapsedMs: this.elapsedMs,
      ...(layers ? { layerGradNorms: layers } : {}),
    };
    this.lastTrain = record;
    this.callbacks.onStep?.(record);
    return record;
  }

  /** Mean validation loss over the first `maxBatches` evaluation batches (weighted by tokens). */
  evaluate(maxBatches = this.config.evalBatches): EvalRecord {
    const t0 = performance.now();
    let lossSum = 0;
    let tokens = 0;
    noGrad(() => {
      for (const batch of evalBatches(
        this.data.val,
        this.config.batchSize,
        this.config.seqLen,
        maxBatches,
      )) {
        const n = batch.batchSize * batch.seqLen;
        const { loss } = this.model.forward(batch.inputs, {
          B: batch.batchSize,
          T: batch.seqLen,
          targets: batch.targets,
        });
        lossSum += (loss as Tensor).item() * n;
        tokens += n;
      }
    });
    const record: EvalRecord = {
      type: 'eval',
      step: this.step,
      valLoss: tokens > 0 ? lossSum / tokens : Number.NaN,
      valTokens: tokens,
      evalMs: performance.now() - t0,
    };
    this.lastEval = record;
    this.callbacks.onEval?.(record);
    return record;
  }

  /**
   * Train until `config.steps` (continuing from `step` after a resume), with
   * evaluations at the start, every `evalEvery` steps and at the end. Yields to
   * the event loop between steps, so a stop request (Ctrl-C) is seen.
   * Returns why it ended.
   */
  async run(): Promise<'end' | 'stopped'> {
    const { steps, evalEvery, ckptEvery } = this.config;
    if (this.step === 0) this.evaluate();
    while (this.step < steps) {
      this.trainStep();
      if (this.step % evalEvery === 0 || this.step === steps) this.evaluate();
      await new Promise((resolve) => setTimeout(resolve, 0)); // let signal handlers run
      if (this.stopRequested) {
        await this.callbacks.onCheckpoint?.(this, 'stopped');
        return 'stopped';
      }
      if (ckptEvery > 0 && this.step % ckptEvery === 0 && this.step < steps) {
        await this.callbacks.onCheckpoint?.(this, 'interval');
      }
    }
    await this.callbacks.onCheckpoint?.(this, 'end');
    return 'end';
  }

  getState(): TrainerState {
    return {
      step: this.step,
      tokensSeen: this.tokensSeen,
      elapsedMs: this.elapsedMs,
      optimizer: this.optimizer.state(),
      sampler: this.sampler.getState(),
    };
  }

  setState(state: TrainerState): void {
    this.step = state.step;
    this.tokensSeen = state.tokensSeen;
    this.elapsedMs = state.elapsedMs;
    this.optimizer.loadState(state.optimizer);
    this.sampler.setState(state.sampler);
  }
}
