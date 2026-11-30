/**
 * Token and positional embeddings: the start of the residual stream
 * (spec §3.2, steps 4–5).
 *
 *   x[b, t] = wte[ids[b, t]] + wpe[t]
 *
 * wte (token embeddings, [V, d]) gives each token id a vector; wpe (learned
 * positional embeddings, [n_ctx, d]) gives each position one. Attention by
 * itself ignores order, so the position vector is the only way the model
 * knows where in the sequence a token is.
 *
 * This is a function rather than a module: the GPT model owns `wte` and
 * `wpe` at the top level (.notes/decisions.md D-6), because the tied output
 * head reuses `wte`.
 */
import { add, embedding } from '../autograd/ops';
import type { Tensor } from '../tensor/tensor';

export interface EmbeddingParams {
  /** Token embeddings [V, d]. */
  wte: Tensor;
  /** Positional embeddings [n_ctx, d]. */
  wpe: Tensor;
}

/** Passes an activation through a hook site; the identity when there are no hooks. */
export type HookFn = (site: string, activation: Tensor) => Tensor;

const noHooks: HookFn = (_, activation) => activation;

/**
 * Embed a batch of token ids: `ids` holds B sequences of T tokens, row-major.
 * Returns x [B, T, d]. Hook sites: `hook_embed` (token part) and
 * `hook_pos_embed` (position part), both [B, T, d].
 */
export function embed(
  { wte, wpe }: EmbeddingParams,
  ids: ArrayLike<number>,
  B: number,
  T: number,
  hook: HookFn = noHooks,
): Tensor {
  if (ids.length !== B * T) {
    throw new RangeError(
      `embed: got ${ids.length} token ids for B = ${B}, T = ${T} (expected ${B * T})`,
    );
  }
  const nCtx = wpe.shape[0] as number;
  if (T > nCtx) {
    throw new RangeError(`embed: sequence length ${T} exceeds the context length ${nCtx}`);
  }
  const tokens = hook('hook_embed', embedding(wte, ids, [B, T]));

  // Position t for every token. Repeating positions per sequence makes the
  // backward pass sum each position's gradient over the batch.
  const positions = new Int32Array(B * T);
  for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) positions[b * T + t] = t;
  const pos = hook('hook_pos_embed', embedding(wpe, positions, [B, T]));

  return add(tokens, pos);
}
