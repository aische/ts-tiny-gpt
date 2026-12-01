/**
 * Fused ops: the three Transformer operations whose backward passes are worth
 * deriving by hand (.notes/decisions.md D-5). Each is one graph node with an
 * explicit backward instead of a chain of primitive ops. That makes the
 * derivation visible, and saves memory: a primitive-op attention would keep
 * several B·H·T·T intermediates per layer.
 */

import { getBackend } from '../tensor/backend';
import { scale as scaleKernel } from '../tensor/kernels/elementwise';
import { LAYERNORM_EPS, layerNormBackward, layerNormForward } from '../tensor/kernels/layernorm';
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
 * Causal scaled dot-product attention, as two differentiable steps so the
 * attention pattern P can be observed or replaced between them (hook_pattern):
 *
 *   P = attentionPattern(q, k) = causalSoftmax(q·kᵀ / √D)
 *   O = attend(P, v)           = P·v
 *
 * Shapes: q, k, v [B, H, T, D]; P [B, H, T, T]; O [B, H, T, D].
 *
 * Backward, given dO (split across the two ops):
 *   attend:            dv = Pᵀ·dO,  dP = dO·vᵀ
 *   attentionPattern:  dS = P ⊙ (dP − rowsum(dP ⊙ P))   (softmax backward; masked entries stay 0)
 *                      dq = dS·k / √D,  dk = dSᵀ·q / √D
 *
 * If a hook replaces P, autograd gets the backward right by itself: v's
 * gradient uses the P that was applied, and q, k only receive gradient if
 * the replacement was computed from the original P.
 */
export function causalAttention(q: Tensor, k: Tensor, v: Tensor): Tensor {
  return attend(attentionPattern(q, k), v);
}

function checkHeads(op: string, ...ts: Tensor[]): [number, number, number, number] {
  const [first] = ts as [Tensor];
  if (first.ndim !== 4 || ts.some((t) => !shapeEq(t.shape, first.shape))) {
    throw new RangeError(
      `${op}: inputs must share a [B, H, T, D] shape, got ${ts.map((t) => fmtShape(t.shape)).join(', ')}`,
    );
  }
  if (ts.some((t) => t.dtype !== first.dtype)) throw new TypeError(`${op}: mixed dtypes`);
  return first.shape as [number, number, number, number];
}

/** P = causalSoftmax(q·kᵀ / √D): attention weights [B, H, T, T]; row i covers positions 0..i. */
export function attentionPattern(q: Tensor, k: Tensor): Tensor {
  const [B, H, T, D] = checkHeads('attentionPattern', q, k);
  const BH = B * H;
  const invSqrtD = 1 / Math.sqrt(D);
  const P = new Tensor(allocate(q.dtype, BH * T * T), [B, H, T, T]);
  getBackend().batchedMatmulABt(q.data, k.data, P.data, BH, T, D, T); // S = q·kᵀ
  scaleKernel(P.data, invSqrtD, P.data);
  causalSoftmax(P.data, P.data, T); // P = causalSoftmax(S / √D), in place

  return record(P, 'attentionPattern', [q, k], (dP) => {
    const dS = allocate(q.dtype, BH * T * T);
    softmaxBackward(P.data, dP.data, dS, BH * T, T);
    scaleKernel(dS, invSqrtD, dS);
    if (q.requiresGrad) getBackend().batchedMatmul(dS, k.data, gradOf(q).data, BH, T, T, D, true); // dq += dS·k/√D
    if (k.requiresGrad)
      getBackend().batchedMatmulAtB(dS, q.data, gradOf(k).data, BH, T, T, D, true); // dk += dSᵀ·q/√D
  });
}

/** O = P·v: each position's output is the attention-weighted average of the values. */
export function attend(P: Tensor, v: Tensor): Tensor {
  const [B, H, T, D] = v.shape as [number, number, number, number];
  if (v.ndim !== 4 || !shapeEq(P.shape, [B, H, T, T])) {
    throw new RangeError(
      `attend: P ${fmtShape(P.shape)} and v ${fmtShape(v.shape)} need shapes [B, H, T, T] and [B, H, T, D]`,
    );
  }
  if (P.dtype !== v.dtype) throw new TypeError('attend: mixed dtypes');
  const BH = B * H;
  const out = new Tensor(allocate(v.dtype, numel(v.shape)), v.shape);
  getBackend().batchedMatmul(P.data, v.data, out.data, BH, T, T, D);

  return record(out, 'attend', [P, v], (dO) => {
    if (v.requiresGrad)
      getBackend().batchedMatmulAtB(P.data, dO.data, gradOf(v).data, BH, T, T, D, true); // dv += Pᵀ·dO
    if (P.requiresGrad)
      getBackend().batchedMatmulABt(dO.data, v.data, gradOf(P).data, BH, T, D, T, true); // dP += dO·vᵀ
  });
}
