/**
 * Causal multi-head self-attention (spec §3.1: 4 heads × 32 dimensions).
 *
 * Each position builds a query ("what am I looking for?"), a key ("what do I
 * contain?") and a value ("what do I pass on?"). A position attends to every
 * earlier position (and itself) in proportion to how well its query matches
 * their keys, and receives the weighted average of their values. Several heads
 * do this in parallel on separate slices of the embedding, so each head can
 * track a different relationship. The heads' outputs are concatenated and
 * mixed by an output projection.
 *
 *   qkv = x·w_qkv + b_qkv                [B, T, 3C]   one fused projection
 *   q, k, v = split(qkv) → per head      [B, H, T, D] D = C / H
 *   P = causalSoftmax(q·kᵀ / √D)         [B, H, T, T]
 *   z = P·v                              [B, H, T, D] each head's output
 *   out = merge(z)·w_o + b_o             [B, T, C]
 *
 * Hook sites (prefixed with the module path, e.g. "blocks.0.attn."):
 *   hook_q, hook_k, hook_v   [B, H, T, D]
 *   hook_pattern             [B, H, T, T]  attention weights (post-softmax)
 *   hook_z                   [B, H, T, D]  per-head outputs; zero a head here to ablate it
 *   hook_out                 [B, T, C]     what the layer adds to the residual stream
 */
import { attend, attentionPattern } from '../autograd/fused';
import { mergeHeads, sliceLast, splitHeads } from '../autograd/ops';
import { GPT2_INIT_STD, normalInit, residualStd } from '../nn/init';
import { linear } from '../nn/linear';
import { Module } from '../nn/module';
import { type DType, type Tensor, zeros } from '../tensor/tensor';
import type { Rng } from '../util/rng';

export interface AttentionOptions {
  /** Index of the Transformer layer, passed to hooks. */
  layer?: number;
  /** Total number of layers; scales the output projection's init (D-10). Default 1. */
  nLayer?: number;
  dtype?: DType;
}

export class CausalSelfAttention extends Module {
  readonly nHead: number;
  readonly layer: number | undefined;
  readonly w_qkv: Tensor;
  readonly b_qkv: Tensor;
  readonly w_o: Tensor;
  readonly b_o: Tensor;

  constructor(dModel: number, nHead: number, rng: Rng, options: AttentionOptions = {}) {
    super();
    if (dModel % nHead !== 0)
      throw new RangeError(`d_model ${dModel} is not divisible by ${nHead} heads`);
    const { layer, nLayer = 1, dtype = 'f32' } = options;
    this.nHead = nHead;
    this.layer = layer;
    this.w_qkv = this.registerParam(
      'w_qkv',
      normalInit([dModel, 3 * dModel], rng, GPT2_INIT_STD, dtype),
    );
    this.b_qkv = this.registerParam('b_qkv', zeros([3 * dModel], dtype));
    this.w_o = this.registerParam(
      'w_o',
      normalInit([dModel, dModel], rng, residualStd(nLayer), dtype),
    );
    this.b_o = this.registerParam('b_o', zeros([dModel], dtype));
  }

  private site(name: string, t: Tensor): Tensor {
    return this.hook(name, t, this.layer);
  }

  /** x [B, T, C] → [B, T, C]. */
  forward(x: Tensor): Tensor {
    const C = x.shape.at(-1) as number;
    const qkv = linear(x, this.w_qkv, this.b_qkv);
    const q = this.site('hook_q', splitHeads(sliceLast(qkv, 0, C), this.nHead));
    const k = this.site('hook_k', splitHeads(sliceLast(qkv, C, 2 * C), this.nHead));
    const v = this.site('hook_v', splitHeads(sliceLast(qkv, 2 * C, 3 * C), this.nHead));
    const P = this.site('hook_pattern', attentionPattern(q, k));
    const z = this.site('hook_z', attend(P, v));
    return this.site('hook_out', linear(mergeHeads(z), this.w_o, this.b_o));
  }
}
