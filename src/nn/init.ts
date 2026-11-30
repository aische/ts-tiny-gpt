/**
 * Weight initialization (.notes/decisions.md D-10). All random draws take an
 * explicit Rng (normally `rng.fork('init')`), so a model's initial weights
 * are fully determined by its seed.
 */
import { type DType, randn, type Tensor } from '../tensor/tensor';
import type { Rng } from '../util/rng';
import type { Shape } from '../util/shape';

/** GPT-2's standard deviation for weight matrices and embeddings. */
export const GPT2_INIT_STD = 0.02;

/**
 * Standard deviation for projections that write into the residual stream
 * (attention output and MLP output): GPT-2 scales them by 1/√(2·nLayer).
 * Every block adds two such outputs to the residual stream; with this scaling,
 * the stream's variance stays roughly constant as layers are added instead of
 * growing with depth.
 */
export function residualStd(nLayer: number, std = GPT2_INIT_STD): number {
  return std / Math.sqrt(2 * nLayer);
}

/**
 * Xavier (Glorot) normal standard deviation √(2 / (fanIn + fanOut)). It keeps
 * activations and gradients at a similar scale through a linear layer.
 */
export function xavierStd(fanIn: number, fanOut: number): number {
  return Math.sqrt(2 / (fanIn + fanOut));
}

/** A tensor of N(0, std²) values. */
export function normalInit(shape: Shape, rng: Rng, std: number, dtype: DType = 'f32'): Tensor {
  return randn(shape, rng, { std, dtype });
}
