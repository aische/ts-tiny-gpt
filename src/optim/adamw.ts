/**
 * AdamW (Loshchilov & Hutter, 2019): Adam with decoupled weight decay.
 *
 * For each parameter p with gradient g, at step t = 1, 2, …:
 *
 *   m = β₁·m + (1 − β₁)·g          running mean of gradients (momentum)
 *   v = β₂·v + (1 − β₂)·g²         running mean of squared gradients
 *   m̂ = m / (1 − β₁ᵗ)              bias correction: m and v start at 0,
 *   v̂ = v / (1 − β₂ᵗ)              so early averages are too small
 *   p ← p − lr · (m̂ / (√v̂ + ε) + wd · p)
 *
 * m̂/√v̂ gives every parameter a step of roughly size lr, whatever the scale
 * of its gradient. "Decoupled" means weight decay (wd·p) is applied to p
 * directly rather than added to the gradient: added to g it would be divided
 * by √v̂ too, and parameters with large gradients would barely be decayed.
 */
import { zeroGrad } from '../autograd/graph';
import { allocate, type Data, type Tensor } from '../tensor/tensor';
import { checkLr, type Optimizer, type ParamGroup, toGroups } from './optimizer';

export interface AdamWOptions {
  lr: number;
  betas?: [number, number];
  eps?: number;
  /** Default weight decay for groups that don't set their own. Default 0. */
  weightDecay?: number;
}

/** Everything needed to continue optimizing exactly (for checkpoints). */
export interface AdamWState {
  /** Number of steps taken so far. */
  step: number;
  /** First and second moments, one array per parameter in construction order. */
  m: Data[];
  v: Data[];
}

export class AdamW implements Optimizer {
  lr: number;
  readonly beta1: number;
  readonly beta2: number;
  readonly eps: number;
  private t = 0;
  private readonly entries: { param: Tensor; weightDecay: number; m: Data; v: Data }[];

  constructor(params: Tensor[] | ParamGroup[], options: AdamWOptions) {
    const { lr, betas = [0.9, 0.95], eps = 1e-8, weightDecay = 0 } = options;
    checkLr(lr);
    const [b1, b2] = betas;
    if (!(b1 >= 0 && b1 < 1 && b2 >= 0 && b2 < 1))
      throw new RangeError(`betas must be in [0, 1), got [${betas}]`);
    this.lr = lr;
    this.beta1 = b1;
    this.beta2 = b2;
    this.eps = eps;
    this.entries = toGroups(params).flatMap((group) =>
      group.params.map((param) => ({
        param,
        weightDecay: group.weightDecay ?? weightDecay,
        m: allocate(param.dtype, param.numel),
        v: allocate(param.dtype, param.numel),
      })),
    );
  }

  /** The optimized parameters, in the order of the `state()` arrays. */
  get params(): Tensor[] {
    return this.entries.map((e) => e.param);
  }

  /** Number of steps taken so far. */
  get stepCount(): number {
    return this.t;
  }

  setLr(lr: number): void {
    checkLr(lr);
    this.lr = lr;
  }

  step(): void {
    this.t++;
    const { lr, beta1, beta2, eps } = this;
    const bc1 = 1 - beta1 ** this.t;
    const bc2 = 1 - beta2 ** this.t;
    for (const { param, weightDecay, m, v } of this.entries) {
      const g = param.grad?.data;
      if (!g) continue;
      const w = param.data;
      for (let i = 0; i < w.length; i++) {
        const gi = g[i] as number;
        const mi = beta1 * (m[i] as number) + (1 - beta1) * gi;
        const vi = beta2 * (v[i] as number) + (1 - beta2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const mHat = mi / bc1;
        const vHat = vi / bc2;
        const wi = w[i] as number;
        w[i] = wi - lr * (mHat / (Math.sqrt(vHat) + eps) + weightDecay * wi);
      }
    }
  }

  zeroGrad(): void {
    zeroGrad(this.entries.map((e) => e.param));
  }

  /** A copy of the optimizer state. */
  state(): AdamWState {
    return {
      step: this.t,
      m: this.entries.map((e) => e.m.slice()),
      v: this.entries.map((e) => e.v.slice()),
    };
  }

  /** Restore state from `state()`; parameters must be in the same order and sizes. */
  loadState(state: AdamWState): void {
    const n = this.entries.length;
    if (state.m.length !== n || state.v.length !== n) {
      throw new RangeError(`AdamW state has ${state.m.length} parameters, optimizer has ${n}`);
    }
    this.entries.forEach((e, i) => {
      const m = state.m[i] as Data;
      const v = state.v[i] as Data;
      if (m.length !== e.m.length || v.length !== e.v.length) {
        throw new RangeError(
          `AdamW state for parameter ${i}${e.param.name ? ` "${e.param.name}"` : ''} has the wrong size`,
        );
      }
      e.m.set(m);
      e.v.set(v);
    });
    this.t = state.step;
  }
}
