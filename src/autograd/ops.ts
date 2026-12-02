/**
 * Differentiable primitive ops (.notes/decisions.md D-5).
 *
 * Each op computes its output with the kernels, then records a backward
 * function (see graph.ts). The backward function receives g = ∂L/∂out and
 * adds ∂L/∂input into each input's gradient, for inputs that need one.
 *
 *   op                 forward                backward
 *   add(a, b)          a + b                  ga += g;  gb += g (or Σ_rows g for a bias)
 *   mul(a, b)          a ⊙ b                  ga += g ⊙ b;  gb += g ⊙ a
 *   scale(a, s)        s·a                    ga += s·g
 *   matmul(a, b)       a·b                    ga += g·bᵀ;  gb += aᵀ·g
 *   matmulT(a, b)      a·bᵀ                   ga += g·b;   gb += gᵀ·a
 *   reshape(a, shape)  same data, new shape   ga += g (reshaped back)
 *   sliceLast(a, s, e) a[..., s:e] (copy)      ga[..., s:e] += g
 *   permute(a, perm)   reorder dimensions     ga += g permuted back
 *   gelu(a)            gelu(a)                ga += g ⊙ gelu'(a)
 *   embedding(W, ids)  rows W[ids]            gW[ids[i]] += g[i]
 *   sum(a), mean(a)    one value              ga += g (÷ n for mean)
 *
 * All inputs of an op must have the same dtype; the output has it too.
 */
import { getBackend } from '../tensor/backend';
import {
  addBias,
  add as addKernel,
  addProduct,
  axpy,
  mul as mulKernel,
  scale as scaleKernel,
} from '../tensor/kernels/elementwise';
import { geluBackward, geluForward } from '../tensor/kernels/gelu';
import {
  inversePermutation,
  permutedShape,
  permute as permuteKernel,
} from '../tensor/kernels/permute';
import { sum as sumKernel, sumRows } from '../tensor/kernels/reduce';
import { allocate, Tensor } from '../tensor/tensor';
import { fmtShape, numel, type Shape, shapeEq } from '../util/shape';
import { gradOf, record } from './graph';

/** A new tensor with zeroed data, for an op's output. */
const output = (shape: Shape, like: Tensor) =>
  new Tensor(allocate(like.dtype, numel(shape)), shape);

function checkDtypes(op: string, ...ts: Tensor[]) {
  const dtype = ts[0]?.dtype;
  if (ts.some((t) => t.dtype !== dtype)) {
    throw new TypeError(
      `${op}: inputs have different dtypes (${ts.map((t) => t.dtype).join(', ')})`,
    );
  }
}

/** Last dimension of a tensor; it must have at least one dimension. */
function lastDim(op: string, t: Tensor): number {
  const d = t.shape.at(-1);
  if (d === undefined) throw new RangeError(`${op}: expected at least one dimension, got a scalar`);
  return d;
}

/**
 * a + b. Either the shapes are equal, or b is a bias vector matching a's last
 * dimension, added to every row (e.g. x[B, T, C] + bias[C]).
 */
export function add(a: Tensor, b: Tensor): Tensor {
  checkDtypes('add', a, b);
  if (shapeEq(a.shape, b.shape)) {
    const out = output(a.shape, a);
    addKernel(a.data, b.data, out.data);
    return record(out, 'add', [a, b], (g) => {
      if (a.requiresGrad) axpy(1, g.data, gradOf(a).data);
      if (b.requiresGrad) axpy(1, g.data, gradOf(b).data);
    });
  }
  const cols = b.ndim === 1 ? b.numel : -1;
  if (a.ndim >= 2 && cols === a.shape.at(-1)) {
    const rows = a.numel / cols;
    const out = output(a.shape, a);
    addBias(a.data, b.data, out.data, rows, cols);
    return record(out, 'add', [a, b], (g) => {
      if (a.requiresGrad) axpy(1, g.data, gradOf(a).data);
      if (b.requiresGrad) sumRows(g.data, gradOf(b).data, rows, cols, true);
    });
  }
  throw new RangeError(
    `add: shapes ${fmtShape(a.shape)} and ${fmtShape(b.shape)} must be equal, or the second must be a bias [${a.shape.at(-1)}]`,
  );
}

/** Elementwise product a ⊙ b (equal shapes). */
export function mul(a: Tensor, b: Tensor): Tensor {
  checkDtypes('mul', a, b);
  if (!shapeEq(a.shape, b.shape)) {
    throw new RangeError(`mul: shapes ${fmtShape(a.shape)} and ${fmtShape(b.shape)} differ`);
  }
  const out = output(a.shape, a);
  mulKernel(a.data, b.data, out.data);
  return record(out, 'mul', [a, b], (g) => {
    if (a.requiresGrad) addProduct(g.data, b.data, gradOf(a).data);
    if (b.requiresGrad) addProduct(g.data, a.data, gradOf(b).data);
  });
}

/** s · a for a constant number s. */
export function scale(a: Tensor, s: number): Tensor {
  const out = output(a.shape, a);
  scaleKernel(a.data, s, out.data);
  return record(out, 'scale', [a], (g) => {
    axpy(s, g.data, gradOf(a).data);
  });
}

/**
 * a · b with a of shape [..., K] and b of shape [K, N] → [..., N].
 * Leading dimensions of a are treated as rows, so x[B, T, C] · W[C, N] works directly.
 */
export function matmul(a: Tensor, b: Tensor): Tensor {
  checkDtypes('matmul', a, b);
  const K = lastDim('matmul', a);
  if (b.ndim !== 2 || b.shape[0] !== K) {
    throw new RangeError(
      `matmul: ${fmtShape(a.shape)} · ${fmtShape(b.shape)} needs b of shape [${K}, N]`,
    );
  }
  const N = b.shape[1] as number;
  const rows = a.numel / K;
  const out = output([...a.shape.slice(0, -1), N], a);
  getBackend().matmul(a.data, b.data, out.data, rows, K, N);
  return record(out, 'matmul', [a, b], (g) => {
    const backend = getBackend();
    if (a.requiresGrad) backend.matmulABt(g.data, b.data, gradOf(a).data, rows, N, K, true);
    if (b.requiresGrad) backend.matmulAtB(a.data, g.data, gradOf(b).data, rows, K, N, true);
  });
}

/**
 * a · bᵀ with a of shape [..., K] and b of shape [N, K] → [..., N].
 * Used for the tied LM head: logits = h · wteᵀ.
 */
export function matmulT(a: Tensor, b: Tensor): Tensor {
  checkDtypes('matmulT', a, b);
  const K = lastDim('matmulT', a);
  if (b.ndim !== 2 || b.shape[1] !== K) {
    throw new RangeError(
      `matmulT: ${fmtShape(a.shape)} · ${fmtShape(b.shape)}ᵀ needs b of shape [N, ${K}]`,
    );
  }
  const N = b.shape[0] as number;
  const rows = a.numel / K;
  const out = output([...a.shape.slice(0, -1), N], a);
  getBackend().matmulABt(a.data, b.data, out.data, rows, K, N);
  return record(out, 'matmulT', [a, b], (g) => {
    const backend = getBackend();
    if (a.requiresGrad) backend.matmul(g.data, b.data, gradOf(a).data, rows, N, K, true);
    if (b.requiresGrad) backend.matmulAtB(g.data, a.data, gradOf(b).data, rows, N, K, true);
  });
}

/**
 * The same data viewed with a new shape (no copy). One dimension may be -1,
 * meaning "whatever makes the element count match".
 */
export function reshape(a: Tensor, shape: readonly number[]): Tensor {
  const inferred = shape.indexOf(-1);
  let newShape = [...shape];
  if (inferred >= 0) {
    const known = numel(shape.filter((_, i) => i !== inferred));
    if (shape.lastIndexOf(-1) !== inferred || known === 0 || a.numel % known !== 0) {
      throw new RangeError(`reshape: can't infer -1 in ${fmtShape(shape)} for ${a.numel} elements`);
    }
    newShape = shape.map((d, i) => (i === inferred ? a.numel / known : d));
  }
  if (numel(newShape) !== a.numel) {
    throw new RangeError(
      `reshape: ${fmtShape(a.shape)} has ${a.numel} elements, ${fmtShape(newShape)} needs ${numel(newShape)}`,
    );
  }
  const out = new Tensor(a.data, newShape);
  return record(out, 'reshape', [a], (g) => {
    axpy(1, g.data, gradOf(a).data);
  });
}

/**
 * Columns start..end-1 of the last dimension: a[..., start:end] (a copy).
 * Attention uses it to split the fused q|k|v projection into its three parts.
 */
export function sliceLast(a: Tensor, start: number, end: number): Tensor {
  const C = lastDim('sliceLast', a);
  if (
    !(Number.isInteger(start) && Number.isInteger(end) && 0 <= start && start < end && end <= C)
  ) {
    throw new RangeError(
      `sliceLast: [${start}, ${end}) is not a valid range of the last dimension (${C})`,
    );
  }
  const width = end - start;
  const rows = a.numel / C;
  const out = output([...a.shape.slice(0, -1), width], a);
  for (let r = 0; r < rows; r++)
    out.data.set(a.data.subarray(r * C + start, r * C + end), r * width);
  return record(out, 'sliceLast', [a], (g) => {
    const ga = gradOf(a).data;
    for (let r = 0; r < rows; r++) {
      for (let j = 0; j < width; j++) {
        const i = r * C + start + j;
        ga[i] = (ga[i] as number) + (g.data[r * width + j] as number);
      }
    }
  });
}

/** Reorder dimensions: output dimension d is input dimension perm[d] (copies the data). */
export function permute(a: Tensor, perm: readonly number[]): Tensor {
  const out = output(permutedShape(a.shape, perm), a);
  permuteKernel(a.data, a.shape, perm, out.data);
  const inverse = inversePermutation(perm);
  return record(out, 'permute', [a], (g) => {
    permuteKernel(g.data, out.shape, inverse, gradOf(a).data, true);
  });
}

/** Swap two dimensions (negative numbers count from the end). */
export function transpose(a: Tensor, dim0 = -2, dim1 = -1): Tensor {
  const n = a.ndim;
  const d0 = dim0 < 0 ? n + dim0 : dim0;
  const d1 = dim1 < 0 ? n + dim1 : dim1;
  const perm = Array.from({ length: n }, (_, i) => i);
  perm[d0] = d1;
  perm[d1] = d0;
  return permute(a, perm);
}

/**
 * [B, T, H·D] → [B, H, T, D]: give each attention head its own slice of the
 * embedding. It's just a reshape to [B, T, H, D] and swapping T with H.
 */
export function splitHeads(x: Tensor, nHead: number): Tensor {
  const [B, T, C] = x.shape as [number, number, number];
  if (x.ndim !== 3 || C % nHead !== 0) {
    throw new RangeError(
      `splitHeads: need [B, T, C] with C divisible by ${nHead}, got ${fmtShape(x.shape)}`,
    );
  }
  return permute(reshape(x, [B, T, nHead, C / nHead]), [0, 2, 1, 3]);
}

/** [B, H, T, D] → [B, T, H·D]: the inverse of `splitHeads`. */
export function mergeHeads(x: Tensor): Tensor {
  const [B, H, T, D] = x.shape as [number, number, number, number];
  if (x.ndim !== 4) throw new RangeError(`mergeHeads: need [B, H, T, D], got ${fmtShape(x.shape)}`);
  return reshape(permute(x, [0, 2, 1, 3]), [B, T, H * D]);
}

/** GELU activation (tanh approximation), elementwise. */
export function gelu(a: Tensor): Tensor {
  const out = output(a.shape, a);
  geluForward(a.data, out.data);
  return record(out, 'gelu', [a], (g) => {
    geluBackward(a.data, g.data, gradOf(a).data, true);
  });
}

/**
 * ReLU, elementwise: max(0, a). The gradient passes where a > 0 (at exactly
 * 0 it is taken as 0). Used by the sparse autoencoder (901).
 */
export function relu(a: Tensor): Tensor {
  const out = output(a.shape, a);
  const x = a.data;
  const y = out.data;
  for (let i = 0; i < x.length; i++) y[i] = Math.max(x[i] as number, 0);
  return record(out, 'relu', [a], (g) => {
    const ga = gradOf(a).data;
    for (let i = 0; i < x.length; i++)
      if ((x[i] as number) > 0) ga[i] = (ga[i] as number) + (g.data[i] as number);
  });
}

/**
 * Look up rows of W[V, D] by token id: output shape [...idsShape, D].
 * Backward adds each output row's gradient to the row it came from; an id
 * used several times collects all of their gradients.
 */
export function embedding(
  W: Tensor,
  ids: ArrayLike<number>,
  idsShape: Shape = [ids.length],
): Tensor {
  if (W.ndim !== 2)
    throw new RangeError(`embedding: table must be [V, D], got ${fmtShape(W.shape)}`);
  if (numel(idsShape) !== ids.length) {
    throw new RangeError(`embedding: ${ids.length} ids don't match shape ${fmtShape(idsShape)}`);
  }
  const [V, D] = W.shape as [number, number];
  const idx = Int32Array.from(ids); // copy, so later changes to `ids` can't affect backward
  for (let i = 0; i < idx.length; i++) {
    const id = ids[i] as number;
    if (!Number.isInteger(id) || id < 0 || id >= V) {
      throw new RangeError(`embedding: id ${id} at position ${i} is outside 0..${V - 1}`);
    }
  }
  const out = output([...idsShape, D], W);
  for (let i = 0; i < idx.length; i++) {
    const row = (idx[i] as number) * D;
    out.data.set(W.data.subarray(row, row + D), i * D);
  }
  return record(out, 'embedding', [W], (g) => {
    const gW = gradOf(W).data;
    for (let i = 0; i < idx.length; i++) {
      const row = (idx[i] as number) * D;
      for (let j = 0; j < D; j++)
        gW[row + j] = (gW[row + j] as number) + (g.data[i * D + j] as number);
    }
  });
}

/** Sum of all elements, as a scalar tensor. */
export function sum(a: Tensor): Tensor {
  const out = output([], a);
  out.data[0] = sumKernel(a.data);
  return record(out, 'sum', [a], (g) => {
    const ga = gradOf(a).data;
    const v = g.data[0] as number;
    for (let i = 0; i < ga.length; i++) ga[i] = (ga[i] as number) + v;
  });
}

/** Mean of all elements, as a scalar tensor. */
export function mean(a: Tensor): Tensor {
  if (a.numel === 0) throw new RangeError('mean: empty tensor');
  const out = output([], a);
  out.data[0] = sumKernel(a.data) / a.numel;
  return record(out, 'mean', [a], (g) => {
    const ga = gradOf(a).data;
    const v = (g.data[0] as number) / a.numel;
    for (let i = 0; i < ga.length; i++) ga[i] = (ga[i] as number) + v;
  });
}
