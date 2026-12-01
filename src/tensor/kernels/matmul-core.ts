/**
 * The inner loops of the matmul kernels, over a range of output rows.
 *
 * `matmul.ts` calls these with the full range (after checking sizes); the
 * worker-thread backend (src/node/matmul-workers.ts) calls them with a slice
 * of rows per thread. Each output element is computed by exactly the same
 * operations in the same order either way, so splitting the rows across
 * threads gives bit-identical results.
 *
 * This file has no imports and uses only erasable TypeScript, so a worker
 * thread can load it directly with Node's type stripping (no bundler, no tsx).
 */
type Data = Float32Array | Float64Array;

/** Rows i0..i1 of C[M,N] = A[M,K] · B[K,N] (loop order i-k-j). */
export function matmulRows(
  a: Data,
  b: Data,
  out: Data,
  K: number,
  N: number,
  i0: number,
  i1: number,
  accumulate: boolean,
): void {
  for (let i = i0; i < i1; i++) {
    const cRow = i * N;
    if (!accumulate) out.fill(0, cRow, cRow + N);
    const aRow = i * K;
    for (let k = 0; k < K; k++) {
      const aik = a[aRow + k] as number;
      const bRow = k * N;
      for (let j = 0; j < N; j++) {
        out[cRow + j] = (out[cRow + j] as number) + aik * (b[bRow + j] as number);
      }
    }
  }
}

/** Rows i0..i1 of C[M,N] = A[M,K] · Bᵀ with B stored as [N,K] (dot products, summed in f64). */
export function matmulABtRows(
  a: Data,
  b: Data,
  out: Data,
  K: number,
  N: number,
  i0: number,
  i1: number,
  accumulate: boolean,
): void {
  for (let i = i0; i < i1; i++) {
    const aRow = i * K;
    const cRow = i * N;
    for (let j = 0; j < N; j++) {
      const bRow = j * K;
      let sum = 0;
      for (let k = 0; k < K; k++) sum += (a[aRow + k] as number) * (b[bRow + k] as number);
      out[cRow + j] = accumulate ? (out[cRow + j] as number) + sum : sum;
    }
  }
}

/**
 * Rows k0..k1 of C[K,N] = Aᵀ · B with A [M,K] and B [M,N] (loop order m-k-j:
 * each output element sums over m in increasing order).
 */
export function matmulAtBRows(
  a: Data,
  b: Data,
  out: Data,
  M: number,
  K: number,
  N: number,
  k0: number,
  k1: number,
  accumulate: boolean,
): void {
  if (!accumulate) out.fill(0, k0 * N, k1 * N);
  for (let m = 0; m < M; m++) {
    const aRow = m * K;
    const bRow = m * N;
    for (let k = k0; k < k1; k++) {
      const amk = a[aRow + k] as number;
      const cRow = k * N;
      for (let j = 0; j < N; j++) {
        out[cRow + j] = (out[cRow + j] as number) + amk * (b[bRow + j] as number);
      }
    }
  }
}
