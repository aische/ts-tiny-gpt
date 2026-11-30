/**
 * Learning-rate schedules: pure functions from the step number (0-based, the
 * step about to be taken) to a learning rate.
 */

export type LrSchedule = (step: number) => number;

export function constant(lr: number): LrSchedule {
  return () => lr;
}

export interface WarmupCosineOptions {
  /** Learning rate at the end of warmup. */
  peak: number;
  warmupSteps: number;
  /** Step at which the decay reaches its minimum (and stays there). */
  totalSteps: number;
  /** Minimum learning rate as a fraction of peak. Default 0.1. */
  minRatio?: number;
}

/**
 * Linear warmup, then cosine decay to `peak · minRatio`:
 *
 *   step < warmup:         peak · (step + 1) / (warmup + 1)
 *   warmup ≤ step ≤ total: min + (peak − min) · ½(1 + cos(π · progress))
 *   step > total:          min
 *
 * Warmup gives Adam's moment estimates a few small steps to settle before
 * full-size updates. Warmup starts just above 0 rather than at 0, so the
 * first step isn't wasted.
 */
export function warmupCosine(options: WarmupCosineOptions): LrSchedule {
  const { peak, warmupSteps, totalSteps, minRatio = 0.1 } = options;
  if (!(peak >= 0)) throw new RangeError(`peak must be >= 0, got ${peak}`);
  if (!(warmupSteps >= 0 && totalSteps > warmupSteps)) {
    throw new RangeError(
      `need 0 <= warmupSteps < totalSteps, got ${warmupSteps} and ${totalSteps}`,
    );
  }
  if (!(minRatio >= 0 && minRatio <= 1))
    throw new RangeError(`minRatio must be in [0, 1], got ${minRatio}`);
  const min = peak * minRatio;
  return (step) => {
    if (step < warmupSteps) return (peak * (step + 1)) / (warmupSteps + 1);
    if (step >= totalSteps) return min;
    const progress = (step - warmupSteps) / (totalSteps - warmupSteps);
    return min + (peak - min) * 0.5 * (1 + Math.cos(Math.PI * progress));
  };
}
