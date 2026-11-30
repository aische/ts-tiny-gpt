/**
 * The feed-forward sublayer (spec §3.1: 128 → 512 → 128, GELU).
 *
 * Attention moves information between positions; the MLP then processes each
 * position on its own. It expands the vector to d_ff = 4·d dimensions,
 * applies GELU, and projects back. The d_ff values after GELU are the
 * "neurons" that neuron analysis looks at (issue 705).
 *
 * Hook sites (prefixed with the module path, e.g. "blocks.0.mlp."):
 *   hook_pre   [B, T, d_ff]  before GELU
 *   hook_post  [B, T, d_ff]  after GELU: the neuron activations
 *   hook_out   [B, T, d]     what the MLP adds to the residual stream
 */
import { gelu } from '../autograd/ops';
import { GPT2_INIT_STD, normalInit, residualStd } from '../nn/init';
import { linear } from '../nn/linear';
import { Module } from '../nn/module';
import { type DType, type Tensor, zeros } from '../tensor/tensor';
import type { Rng } from '../util/rng';

export interface MLPOptions {
  layer?: number;
  /** Total number of layers; scales the output projection's init (D-10). Default 1. */
  nLayer?: number;
  dtype?: DType;
}

export class MLP extends Module {
  readonly layer: number | undefined;
  readonly w_in: Tensor;
  readonly b_in: Tensor;
  readonly w_out: Tensor;
  readonly b_out: Tensor;

  constructor(dModel: number, dFF: number, rng: Rng, options: MLPOptions = {}) {
    super();
    const { layer, nLayer = 1, dtype = 'f32' } = options;
    this.layer = layer;
    this.w_in = this.registerParam('w_in', normalInit([dModel, dFF], rng, GPT2_INIT_STD, dtype));
    this.b_in = this.registerParam('b_in', zeros([dFF], dtype));
    this.w_out = this.registerParam(
      'w_out',
      normalInit([dFF, dModel], rng, residualStd(nLayer), dtype),
    );
    this.b_out = this.registerParam('b_out', zeros([dModel], dtype));
  }

  /** x [B, T, d] → [B, T, d]. */
  forward(x: Tensor): Tensor {
    const pre = this.hook('hook_pre', linear(x, this.w_in, this.b_in), this.layer);
    const post = this.hook('hook_post', gelu(pre), this.layer);
    return this.hook('hook_out', linear(post, this.w_out, this.b_out), this.layer);
  }
}
