/**
 * Fused ops: the three Transformer operations whose backward passes are worth
 * deriving by hand (.notes/decisions.md D-5). Each is one graph node with an
 * explicit backward instead of a chain of primitive ops. That makes the
 * derivation visible, and saves memory: a primitive-op attention would keep
 * several B·H·T·T intermediates per layer.
 */

import { scale as scaleKernel } from '../tensor/kernels/elementwise';
import { LAYERNORM_EPS, layerNormBackward, layerNormForward } from '../tensor/kernels/layernorm';
import { batchedMatmul, batchedMatmulABt, batchedMatmulAtB } from '../tensor/kernels/matmul';
import { causalSoftmax, softmaxBackward } from '../tensor/kernels/softmax';
import { crossEntropy } from '../tensor/kernels/xent';
import { allocate, Tensor } from '../tensor/tensor';
import { fmtShape, numel, shapeEq } from '../util/shape';
import { gradOf, record } from './graph';

/**
 * Layer normalization over the last dimension: y = γ ⊙ (x − μ)/√(σ² + ε) + β.
 * x has shape [..., D]; γ and β have shape [D]. See `layerNormBackward` for
 * the gradient derivation.
 */
export function layerNorm(x: Tensor, gamma: Tensor, beta: Tensor, eps = LAYERNORM_EPS): Tensor {
  const D = x.shape.at(-1);
  if (
    D === undefined ||
    gamma.ndim !== 1 ||
    gamma.numel !== D ||
    !shapeEq(beta.shape, gamma.shape)
  ) {
    throw new RangeError(
      `layerNorm: x ${fmtShape(x.shape)} needs γ and β of shape [${D}], got ${fmtShape(gamma.shape)} and ${fmtShape(beta.shape)}`,
    );
  }
  if (gamma.dtype !== x.dtype || beta.dtype !== x.dtype)
    throw new TypeError('layerNorm: mixed dtypes');
  const rows = x.numel / D;
  const out = new Tensor(allocate(x.dtype, x.numel), x.shape);
  const mean = allocate(x.dtype, rows);
  const rstd = allocate(x.dtype, rows);
  layerNormForward(x.data, gamma.data, beta.data, out.data, mean, rstd, rows, D, eps);

  return record(out, 'layerNorm', [x, gamma, beta], (g) => {
    layerNormBackward(
      x.data,
      gamma.data,
      mean,
      rstd,
      g.data,
      x.requiresGrad ? gradOf(x).data : null,
      gamma.requiresGrad ? gradOf(gamma).data : null,
      beta.requiresGrad ? gradOf(beta).data : null,
      rows,
      D,
    );
  });
}

export interface SoftmaxCrossEntropyOptions {
  /** Target value marking positions to skip (e.g. padding). */
  ignoreIndex?: number;
}

/**
 * Mean cross-entropy of next-token predictions: logits [..., V] against one
 * target id per row. Returns a scalar.
 *
 * Backward: for the mean over n counted rows,
 *   ∂L/∂logits = (softmax(logits) − onehot(target)) / n
 * The softmax's probabilities are saved by the forward pass. Ignored rows get
 * zero gradient.
 */
export function softmaxCrossEntropy(
  logits: Tensor,
  targets: ArrayLike<number>,
  options: SoftmaxCrossEntropyOptions = {},
): Tensor {
  const V = logits.shape.at(-1);
  if (V === undefined)
    throw new RangeError('softmaxCrossEntropy: logits must have a vocabulary dimension');
  const rows = logits.numel / V;
  const tgt = Int32Array.from(targets); // copy, so later changes can't affect backward
  const probs = allocate(logits.dtype, logits.numel);
  const { loss, count } = crossEntropy(logits.data, tgt, rows, V, {
    probs,
    ...(options.ignoreIndex !== undefined ? { ignoreIndex: options.ignoreIndex } : {}),
  });
  const out = new Tensor(allocate(logits.dtype, 1), []);
  out.data[0] = loss;

  return record(out, 'softmaxCrossEntropy', [logits], (g) => {
    if (count === 0) return;
    const scale = (g.data[0] as number) / count;
    const gl = gradOf(logits).data;
    for (let r = 0; r < rows; r++) {
      const t = tgt[r] as number;
      if (options.ignoreIndex !== undefined && t === options.ignoreIndex) continue;
      const row = r * V;
      for (let j = 0; j < V; j++)
        gl[row + j] = (gl[row + j] as number) + scale * (probs[row + j] as number);
      gl[row + t] = (gl[row + t] as number) - scale;
    }
  });
}

/**
 * Causal scaled dot-product attention for all heads at once.
 * q, k, v: [B, H, T, D] → output [B, H, T, D].
 *
 * Forward:
 *   S = q·kᵀ / √D            scores: how much each position matches each other one
 *   P = causalSoftmax(S)     row i: attention weights over positions 0..i
 *   O = P·v                  each position's output: weighted average of values
 *
 * Backward, given dO:
 *   dv = Pᵀ·dO
 *   dP = dO·vᵀ
 *   dS = P ⊙ (dP − rowsum(dP ⊙ P))    softmax backward; masked entries stay 0
 *   dq = dS·k / √D
 *   dk = dSᵀ·q / √D
 *
 * Keeps P (B·H·T·T values) for the backward pass.
 * Not yet supported: replacing P through a hook (issue 304), which must also
 * change what backward uses.
 */
export function causalAttention(q: Tensor, k: Tensor, v: Tensor): Tensor {
  if (q.ndim !== 4 || !shapeEq(q.shape, k.shape) || !shapeEq(q.shape, v.shape)) {
    throw new RangeError(
      `causalAttention: q, k, v must share a [B, H, T, D] shape, got ${fmtShape(q.shape)}, ${fmtShape(k.shape)}, ${fmtShape(v.shape)}`,
    );
  }
  if (k.dtype !== q.dtype || v.dtype !== q.dtype)
    throw new TypeError('causalAttention: mixed dtypes');
  const [B, H, T, D] = q.shape as [number, number, number, number];
  const BH = B * H;
  const invSqrtD = 1 / Math.sqrt(D);

  const P = allocate(q.dtype, BH * T * T);
  batchedMatmulABt(q.data, k.data, P, BH, T, D, T); // S = q·kᵀ
  scaleKernel(P, invSqrtD, P);
  causalSoftmax(P, P, T); // P = causalSoftmax(S / √D), in place
  const out = new Tensor(allocate(q.dtype, numel(q.shape)), q.shape);
  batchedMatmul(P, v.data, out.data, BH, T, T, D); // O = P·v

  return record(out, 'causalAttention', [q, k, v], (g) => {
    if (v.requiresGrad) batchedMatmulAtB(P, g.data, gradOf(v).data, BH, T, T, D, true); // dv += Pᵀ·dO
    if (!q.requiresGrad && !k.requiresGrad) return;
    const dS = allocate(q.dtype, BH * T * T);
    batchedMatmulABt(g.data, v.data, dS, BH, T, D, T); // dP = dO·vᵀ
    softmaxBackward(P, dS, dS, BH * T, T); // dS, in place
    scaleKernel(dS, invSqrtD, dS);
    if (q.requiresGrad) batchedMatmul(dS, k.data, gradOf(q).data, BH, T, T, D, true); // dq += dS·k/√D
    if (k.requiresGrad) batchedMatmulAtB(dS, q.data, gradOf(k).data, BH, T, T, D, true); // dk += dSᵀ·q/√D
  });
}
