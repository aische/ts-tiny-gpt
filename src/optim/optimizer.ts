import type { Tensor } from '../tensor/tensor';

/** Parameters that share optimizer settings (e.g. "no weight decay for biases"). */
export interface ParamGroup {
  params: Tensor[];
  /** Overrides the optimizer's default weight decay for this group. */
  weightDecay?: number;
}

export interface Optimizer {
  /** Current learning rate. */
  readonly lr: number;
  /** Set the learning rate, e.g. from a schedule before each step. */
  setLr(lr: number): void;
  /** Update every parameter that has a gradient. Parameters without one are skipped. */
  step(): void;
  /** Reset all parameter gradients to zero. */
  zeroGrad(): void;
}

/** Accept a plain list of parameters (one group) or explicit groups. */
export function toGroups(params: Tensor[] | ParamGroup[]): ParamGroup[] {
  if (params.length === 0) return [];
  return 'params' in (params[0] as object)
    ? (params as ParamGroup[])
    : [{ params: params as Tensor[] }];
}

export function checkLr(lr: number): void {
  if (!(lr >= 0) || !Number.isFinite(lr))
    throw new RangeError(`learning rate must be finite and >= 0, got ${lr}`);
}
