/**
 * What training records (spec §7.4). One JSON object per line in
 * runs/<name>/metrics.jsonl; the "type" field tells the kinds apart.
 */
import type { Tensor } from '../tensor/tensor';

export interface TrainStepRecord {
  type: 'train';
  /** Optimizer steps completed, counting this one. */
  step: number;
  /** Learning rate used for this step. */
  lr: number;
  /** Mean next-token loss of this step's batch. */
  trainLoss: number;
  /** Global gradient norm before clipping. */
  gradNorm: number;
  /** Whether clipping scaled the gradients down. */
  clipped: boolean;
  /** Norm of all parameters after the step. */
  paramNorm: number;
  /** ‖Δθ‖ / ‖θ‖: how much this step changed the weights, relative to their size. */
  updateRatio: number;
  /** Total tokens trained on so far. */
  tokensSeen: number;
  /** Tokens per second for this step. */
  tokensPerSec: number;
  /** Duration of this step. */
  stepMs: number;
  /** Total training time so far (excluding evaluation). */
  elapsedMs: number;
  /** Gradient norm per part of the model, every `layerStatsEvery` steps. */
  layerGradNorms?: Record<string, number>;
}

export interface EvalRecord {
  type: 'eval';
  step: number;
  /** Mean next-token loss on the evaluated validation tokens. */
  valLoss: number;
  /** Number of validation tokens evaluated. */
  valTokens: number;
  evalMs: number;
}

export type MetricsRecord = TrainStepRecord | EvalRecord;

/**
 * Gradient norm per part of the model: the embeddings, each block, the final
 * LayerNorm (the first one or two parts of the parameter name). Shows which
 * layers are learning, and where gradients explode or vanish.
 */
export function layerGradNorms(named: Iterable<[string, Tensor]>): Record<string, number> {
  const sums: Record<string, number> = {};
  for (const [name, p] of named) {
    const parts = name.split('.');
    const group = parts[0] === 'blocks' ? `${parts[0]}.${parts[1]}` : (parts[0] as string);
    const g = p.grad?.data;
    if (!g) continue;
    let s = 0;
    for (let i = 0; i < g.length; i++) s += (g[i] as number) * (g[i] as number);
    sums[group] = (sums[group] ?? 0) + s;
  }
  return Object.fromEntries(Object.entries(sums).map(([k, v]) => [k, Math.sqrt(v)]));
}
