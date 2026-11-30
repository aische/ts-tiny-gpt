/**
 * A Transformer block (pre-LayerNorm, as in GPT-2; .notes/decisions.md D-10).
 *
 *   resid_pre  = x
 *   resid_mid  = resid_pre + attn(ln1(resid_pre))
 *   resid_post = resid_mid + mlp(ln2(resid_mid))
 *
 * The residual stream runs straight through the block: attention and the MLP
 * each read a normalized copy of it and *add* their result back. So every
 * sublayer only has to learn a change to the stream, gradients have a direct
 * path back to the embeddings, and the stream at any point is a sum of
 * contributions interpretability tools can take apart.
 *
 * Hook sites (prefixed with the block path, e.g. "blocks.0."):
 *   hook_resid_pre, hook_resid_mid, hook_resid_post   [B, T, d]
 * plus the attention ("attn.") and MLP ("mlp.") sites.
 */
import { add } from '../autograd/ops';
import { Module } from '../nn/module';
import type { DType, Tensor } from '../tensor/tensor';
import type { Rng } from '../util/rng';
import { CausalSelfAttention } from './attention';
import { LayerNorm } from './layernorm';
import { MLP } from './mlp';

export interface BlockConfig {
  dModel: number;
  nHead: number;
  dFF: number;
  /** Total number of blocks in the model (scales residual-projection init). */
  nLayer: number;
  lnEps?: number;
  dtype?: DType;
}

export class TransformerBlock extends Module {
  readonly layer: number;
  readonly ln1: LayerNorm;
  readonly attn: CausalSelfAttention;
  readonly ln2: LayerNorm;
  readonly mlp: MLP;

  constructor(layer: number, config: BlockConfig, rng: Rng) {
    super();
    const { dModel, nHead, dFF, nLayer, dtype = 'f32' } = config;
    const lnOptions = { dtype, ...(config.lnEps !== undefined ? { eps: config.lnEps } : {}) };
    this.layer = layer;
    this.ln1 = this.registerModule('ln1', new LayerNorm(dModel, lnOptions));
    this.attn = this.registerModule(
      'attn',
      new CausalSelfAttention(dModel, nHead, rng, { layer, nLayer, dtype }),
    );
    this.ln2 = this.registerModule('ln2', new LayerNorm(dModel, lnOptions));
    this.mlp = this.registerModule('mlp', new MLP(dModel, dFF, rng, { layer, nLayer, dtype }));
  }

  /** x [B, T, d] → [B, T, d]. */
  forward(x: Tensor): Tensor {
    const pre = this.hook('hook_resid_pre', x, this.layer);
    const mid = this.hook(
      'hook_resid_mid',
      add(pre, this.attn.forward(this.ln1.forward(pre))),
      this.layer,
    );
    return this.hook(
      'hook_resid_post',
      add(mid, this.mlp.forward(this.ln2.forward(mid))),
      this.layer,
    );
  }
}
