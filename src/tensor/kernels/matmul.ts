/**
 * Matrix multiplication kernels on flat row-major arrays.
 *
 * Three variants cover everything a Transformer needs without ever copying a
 * transpose:
 *
 *   matmul     C[M,N] = A[M,K] · B[K,N]     forward of x·W, dX = dY·W for the tied head
 *   matmulABt  C[M,N] = A[M,K] · B[N,K]ᵀ    dX = dY·Wᵀ; the tied LM head h·wteᵀ; attention q·kᵀ
 *   matmulAtB  C[K,N] = A[M,K]ᵀ · B[M,N]    dW = Xᵀ·dY
 *
 * Each loop order keeps the innermost loop walking memory contiguously, which
 * is most of what makes a JS matmul fast. The loops live in matmul-core.ts, so
 * the worker-thread backend runs exactly the same code on slices of rows.
 *
 * With `accumulate`, results are added to `out` instead of overwriting it.
 * Backward passes use this to sum gradients without a temporary array.
 *
 * Precision: `matmul` and `matmulAtB` accumulate partial sums in `out`, so for
 * f32 every partial sum is rounded to f32 (relative error grows roughly with
 * K · 6e-8, fine for K ≤ a few thousand). `matmulABt` sums each dot product in
 * a JS number (f64) and rounds once.
 */
import type { Data } from '../tensor';
import { checkLength, checkNoOverlap } from './check';
import { matmulABtRows, matmulAtBRows, matmulRows } from './matmul-core';

/** C[M,N] = A[M,K] · B[K,N]. Loop order i-k-j: the inner loop runs along rows of B and C. */
export function matmul(
  a: Data,
  b: Data,
  out: Data,
  M: number,
  K: number,
  N: number,
  accumulate = false,
): void {
  checkLength(a, M * K, 'A', 'matmul');
  checkLength(b, K * N, 'B', 'matmul');
  checkLength(out, M * N, 'out', 'matmul');
  checkNoOverlap(out, a, 'A', 'matmul');
  checkNoOverlap(out, b, 'B', 'matmul');

  matmulRows(a, b, out, K, N, 0, M, accumulate);
}

/** C[M,N] = A[M,K] · Bᵀ, where B is stored as [N,K]. Each entry is a dot product of two rows. */
export function matmulABt(
  a: Data,
  b: Data,
  out: Data,
  M: number,
  K: number,
  N: number,
  accumulate = false,
): void {
  checkLength(a, M * K, 'A', 'matmulABt');
  checkLength(b, N * K, 'B', 'matmulABt');
  checkLength(out, M * N, 'out', 'matmulABt');
  checkNoOverlap(out, a, 'A', 'matmulABt');
  checkNoOverlap(out, b, 'B', 'matmulABt');

  matmulABtRows(a, b, out, K, N, 0, M, accumulate);
}

/** C[K,N] = Aᵀ · B, where A is [M,K] and B is [M,N]. Loop order m-k-j: each row pair adds an outer product. */
export function matmulAtB(
  a: Data,
  b: Data,
  out: Data,
  M: number,
  K: number,
  N: number,
  accumulate = false,
): void {
  checkLength(a, M * K, 'A', 'matmulAtB');
  checkLength(b, M * N, 'B', 'matmulAtB');
  checkLength(out, K * N, 'out', 'matmulAtB');
  checkNoOverlap(out, a, 'A', 'matmulAtB');
  checkNoOverlap(out, b, 'B', 'matmulAtB');

  matmulAtBRows(a, b, out, M, K, N, 0, K, accumulate);
}

type MatmulKernel = typeof matmul;

/**
 * Run a matmul variant over `batch` independent matrix pairs stored back to
 * back, e.g. all (batch, head) pairs in attention.
 */
function batched(kernel: MatmulKernel, aSize: number, bSize: number, outSize: number) {
  return (
    a: Data,
    b: Data,
    out: Data,
    batch: number,
    M: number,
    K: number,
    N: number,
    accumulate = false,
  ) => {
    const name = `batched ${kernel.name}`;
    checkLength(a, batch * aSize, 'A', name);
    checkLength(b, batch * bSize, 'B', name);
    checkLength(out, batch * outSize, 'out', name);
    for (let i = 0; i < batch; i++) {
      kernel(
        a.subarray(i * aSize, (i + 1) * aSize),
        b.subarray(i * bSize, (i + 1) * bSize),
        out.subarray(i * outSize, (i + 1) * outSize),
        M,
        K,
        N,
        accumulate,
      );
    }
  };
}

// Per-matrix sizes depend on M, K, N, so each batched variant computes them per call.

/** `batch` products C[M,N] = A[M,K] · B[K,N]. */
export function batchedMatmul(
  a: Data,
  b: Data,
  out: Data,
  batch: number,
  M: number,
  K: number,
  N: number,
  accumulate = false,
): void {
  batched(matmul, M * K, K * N, M * N)(a, b, out, batch, M, K, N, accumulate);
}

/** `batch` products C[M,N] = A[M,K] · B[N,K]ᵀ (e.g. attention scores q·kᵀ per head). */
export function batchedMatmulABt(
  a: Data,
  b: Data,
  out: Data,
  batch: number,
  M: number,
  K: number,
  N: number,
  accumulate = false,
): void {
  batched(matmulABt, M * K, N * K, M * N)(a, b, out, batch, M, K, N, accumulate);
}

/** `batch` products C[K,N] = A[M,K]ᵀ · B[M,N]. */
export function batchedMatmulAtB(
  a: Data,
  b: Data,
  out: Data,
  batch: number,
  M: number,
  K: number,
  N: number,
  accumulate = false,
): void {
  batched(matmulAtB, M * K, M * N, K * N)(a, b, out, batch, M, K, N, accumulate);
}
