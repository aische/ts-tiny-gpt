/**
 * Linear layer: y = x·W + b, with W stored as [in, out] (D-6). PyTorch's
 * nn.Linear stores [out, in] instead, which matters when comparing weights.
 */
import { add, matmul } from '../autograd/ops';
import { type DType, type Tensor, zeros } from '../tensor/tensor';
import type { Rng } from '../util/rng';
import { normalInit, xavierStd } from './init';
import { Module } from './module';

/** y = x·W + b as a function, for modules that register W and b themselves. */
export function linear(x: Tensor, W: Tensor, b?: Tensor | null): Tensor {
  const y = matmul(x, W);
  return b ? add(y, b) : y;
}

export interface LinearOptions {
  bias?: boolean;
  /** Standard deviation of the initial weights. Default: Xavier, √(2 / (in + out)). */
  std?: number;
  dtype?: DType;
}

export class Linear extends Module {
  readonly W: Tensor;
  readonly b: Tensor | null;

  constructor(inFeatures: number, outFeatures: number, rng: Rng, options: LinearOptions = {}) {
    super();
    const { bias = true, std = xavierStd(inFeatures, outFeatures), dtype = 'f32' } = options;
    this.W = this.registerParam('W', normalInit([inFeatures, outFeatures], rng, std, dtype));
    this.b = bias ? this.registerParam('b', zeros([outFeatures], dtype)) : null;
  }

  forward(x: Tensor): Tensor {
    return linear(x, this.W, this.b);
  }
}
