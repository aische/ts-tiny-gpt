// WebAssembly SIMD matmul kernels (issue 902), written in AssemblyScript.
// Build: pnpm build:wasm (writes src/tensor/wasm/matmul-module.ts).
//
// All pointers are byte offsets into this module's memory; all matrices are
// row-major f32. The host (src/tensor/wasm/backend.ts) copies operands in,
// calls a kernel and copies the result out.

/**
 * C[M,N] (+)= A[M,K] · B[K,N].
 *
 * Register blocking: each pass computes a 4 × 8 tile of C in 8 SIMD
 * accumulators (4 rows × 2 vectors of 4 floats) over the whole K loop, so C
 * is read and written once per tile and every B load feeds 4 rows.
 * Each element sums its K products in increasing k order (in f32), then is
 * added to C when accumulating.
 */
export function gemm(a: usize, b: usize, c: usize, M: i32, K: i32, N: i32, accumulate: bool): void {
  const rowB = <usize>N << 2;
  const rowA = <usize>K << 2;
  let i = 0;
  for (; i + 4 <= M; i += 4) {
    const a0 = a + <usize>i * rowA;
    const a1 = a0 + rowA;
    const a2 = a1 + rowA;
    const a3 = a2 + rowA;
    const c0 = c + <usize>i * rowB;
    let j = 0;
    for (; j + 8 <= N; j += 8) {
      let s00 = f32x4.splat(0), s01 = f32x4.splat(0);
      let s10 = f32x4.splat(0), s11 = f32x4.splat(0);
      let s20 = f32x4.splat(0), s21 = f32x4.splat(0);
      let s30 = f32x4.splat(0), s31 = f32x4.splat(0);
      let bp = b + (<usize>j << 2);
      for (let k = 0; k < K; k++) {
        const b0 = v128.load(bp);
        const b1 = v128.load(bp, 16);
        const off = <usize>k << 2;
        const x0 = f32x4.splat(load<f32>(a0 + off));
        const x1 = f32x4.splat(load<f32>(a1 + off));
        const x2 = f32x4.splat(load<f32>(a2 + off));
        const x3 = f32x4.splat(load<f32>(a3 + off));
        s00 = f32x4.add(s00, f32x4.mul(x0, b0));
        s01 = f32x4.add(s01, f32x4.mul(x0, b1));
        s10 = f32x4.add(s10, f32x4.mul(x1, b0));
        s11 = f32x4.add(s11, f32x4.mul(x1, b1));
        s20 = f32x4.add(s20, f32x4.mul(x2, b0));
        s21 = f32x4.add(s21, f32x4.mul(x2, b1));
        s30 = f32x4.add(s30, f32x4.mul(x3, b0));
        s31 = f32x4.add(s31, f32x4.mul(x3, b1));
        bp += rowB;
      }
      const p = c0 + (<usize>j << 2);
      store2(p, s00, s01, accumulate);
      store2(p + rowB, s10, s11, accumulate);
      store2(p + 2 * rowB, s20, s21, accumulate);
      store2(p + 3 * rowB, s30, s31, accumulate);
    }
    // Columns left over (fewer than 8): one row at a time.
    if (j < N) for (let r = 0; r < 4; r++) rowTail(a, b, c, i + r, j, K, N, accumulate);
  }
  // Rows left over (fewer than 4).
  for (; i < M; i++) rowTail(a, b, c, i, 0, K, N, accumulate);
}

@inline
function store2(p: usize, s0: v128, s1: v128, accumulate: bool): void {
  if (accumulate) {
    v128.store(p, f32x4.add(v128.load(p), s0));
    v128.store(p, f32x4.add(v128.load(p, 16), s1), 16);
  } else {
    v128.store(p, s0);
    v128.store(p, s1, 16);
  }
}

/** Row i of C, columns j0..N: vectors of 4, then single floats. */
function rowTail(a: usize, b: usize, c: usize, i: i32, j0: i32, K: i32, N: i32, accumulate: bool): void {
  const rowB = <usize>N << 2;
  const ai = a + ((<usize>i * <usize>K) << 2);
  const ci = c + ((<usize>i * <usize>N) << 2);
  let j = j0;
  for (; j + 4 <= N; j += 4) {
    let s = f32x4.splat(0);
    let bp = b + (<usize>j << 2);
    for (let k = 0; k < K; k++) {
      s = f32x4.add(s, f32x4.mul(f32x4.splat(load<f32>(ai + (<usize>k << 2))), v128.load(bp)));
      bp += rowB;
    }
    const p = ci + (<usize>j << 2);
    v128.store(p, accumulate ? f32x4.add(v128.load(p), s) : s);
  }
  for (; j < N; j++) {
    let s: f32 = 0;
    for (let k = 0; k < K; k++)
      s += load<f32>(ai + (<usize>k << 2)) * load<f32>(b + ((<usize>k * <usize>N + <usize>j) << 2));
    const p = ci + (<usize>j << 2);
    store<f32>(p, accumulate ? load<f32>(p) + s : s);
  }
}

/** `batch` products stored back to back. */
export function gemmBatched(a: usize, b: usize, c: usize, batch: i32, M: i32, K: i32, N: i32, accumulate: bool): void {
  const sa = (<usize>M * <usize>K) << 2;
  const sb = (<usize>K * <usize>N) << 2;
  const sc = (<usize>M * <usize>N) << 2;
  for (let i = 0; i < batch; i++)
    gemm(a + <usize>i * sa, b + <usize>i * sb, c + <usize>i * sc, M, K, N, accumulate);
}

/** out[C,R] = in[R,C]ᵀ for `batch` matrices stored back to back, in 8 × 8 blocks. */
export function transposeBatched(src: usize, dst: usize, batch: i32, R: i32, C: i32): void {
  const size = (<usize>R * <usize>C) << 2;
  for (let n = 0; n < batch; n++) {
    const s = src + <usize>n * size;
    const d = dst + <usize>n * size;
    for (let r0 = 0; r0 < R; r0 += 8) {
      const r1 = min(r0 + 8, R);
      for (let c0 = 0; c0 < C; c0 += 8) {
        const c1 = min(c0 + 8, C);
        for (let r = r0; r < r1; r++)
          for (let c = c0; c < c1; c++)
            store<f32>(d + ((<usize>c * <usize>R + <usize>r) << 2), load<f32>(s + ((<usize>r * <usize>C + <usize>c) << 2)));
      }
    }
  }
}
