/**
 * The GPT model: a decoder-only Transformer (spec §3.2).
 *
 *   token ids [B, T]
 *   → x = wte[ids] + wpe[positions]           embeddings (the residual stream starts here)
 *   → x = block_l(x) for l = 0 … L−1          attention + MLP, each adding to the stream
 *   → h = ln_f(x)                             final LayerNorm
 *   → logits = h · wteᵀ                       [B, T, V]: a score for every next token
 *
 * The output head is *tied* to the token embeddings (spec §3.1): the same
 * matrix wte that maps tokens to vectors maps vectors back to token scores.
 * That saves V·d parameters, and wte receives gradient from both uses.
 *
 * Parameter names and hook sites follow .notes/decisions.md D-6. Top-level
 * hooks: hook_embed, hook_pos_embed, ln_f.hook_normalized [B, T, d],
 * hook_logits [B, T, V].
 */
import { matmulT } from '../autograd/ops';
import { GPT2_INIT_STD, normalInit } from '../nn/init';
import { Module, ModuleList } from '../nn/module';
import type { DType, Tensor } from '../tensor/tensor';
import { Rng } from '../util/rng';
import { TransformerBlock } from './block';
import { type ModelConfig, validateConfig } from './config';
import { embed } from './embeddings';
import { LayerNorm } from './layernorm';

export interface GPTOptions {
  /** Seed for the initial weights (uses the "init" stream of this seed, D-9). Default "gpt". */
  seed?: string | number;
  dtype?: DType;
}

export class GPT extends Module {
  readonly config: Readonly<ModelConfig>;
  readonly wte: Tensor;
  readonly wpe: Tensor;
  readonly blocks: ModuleList<TransformerBlock>;
  readonly ln_f: LayerNorm;

  constructor(config: ModelConfig, options: GPTOptions = {}) {
    super();
    validateConfig(config);
    this.config = Object.freeze({ ...config });
    const { seed = 'gpt', dtype = 'f32' } = options;
    const { vocabSize, nCtx, dModel, nLayer, lnEps } = config;
    const rng = new Rng(seed).fork('init');

    const noDecay = { decay: false }; // embedding tables aren't weight-decayed (D-10)
    this.wte = this.registerParam(
      'wte',
      normalInit([vocabSize, dModel], rng, GPT2_INIT_STD, dtype),
      noDecay,
    );
    this.wpe = this.registerParam(
      'wpe',
      normalInit([nCtx, dModel], rng, GPT2_INIT_STD, dtype),
      noDecay,
    );
    const blockConfig = { ...config, dtype, ...(lnEps !== undefined ? { lnEps } : {}) };
    this.blocks = this.registerModule(
      'blocks',
      new ModuleList(
        Array.from({ length: nLayer }, (_, l) => new TransformerBlock(l, blockConfig, rng)),
      ),
    );
    this.ln_f = this.registerModule(
      'ln_f',
      new LayerNorm(dModel, { dtype, ...(lnEps !== undefined ? { eps: lnEps } : {}) }),
    );
  }

  /** Next-token logits for B sequences of T token ids (row-major): [B, T, V]. */
  logits(ids: ArrayLike<number>, B: number, T: number): Tensor {
    let x = embed(this, ids, B, T, (site, act) => this.hook(site, act));
    for (const block of this.blocks) x = block.forward(x);
    const h = this.hook('ln_f.hook_normalized', this.ln_f.forward(x));
    return this.hook('hook_logits', matmulT(h, this.wte));
  }
}
