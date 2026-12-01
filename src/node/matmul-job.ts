/**
 * One matmul job shared between the main thread and the worker threads
 * (issue 506). Both sides run `runChunks`: they claim chunks of output rows
 * from a shared counter until none are left, so fast and slow cores (the M2
 * Pro has 8 performance and 4 efficiency cores) share the work dynamically.
 *
 * Imports use explicit .ts extensions and no other modules of the project, so
 * worker threads load this file with Node's built-in type stripping.
 */
import { matmulABtRows, matmulAtBRows, matmulRows } from '../tensor/kernels/matmul-core.ts';

export const Op = { matmul: 1, matmulABt: 2, matmulAtB: 3, stop: 9 } as const;

/** Slots of the shared Int32Array that describes the current job. */
export const Slot = {
  generation: 0, // incremented for every job; workers wait for it to change
  op: 1,
  f64: 2,
  batch: 3,
  M: 4,
  K: 5,
  N: 6,
  accumulate: 7,
  chunkRows: 8, // output rows per chunk
  nextChunk: 9, // next unclaimed chunk
  done: 10, // workers finished with this job
  error: 11, // 1 if a worker failed
} as const;
export const CONTROL_SLOTS = 16;

export interface SharedBuffers {
  control: SharedArrayBuffer;
  a: SharedArrayBuffer;
  b: SharedArrayBuffer;
  out: SharedArrayBuffer;
}

/** The first `length` elements of a shared buffer, as f32 or f64. */
export function sharedView(
  buffer: SharedArrayBuffer,
  f64: boolean,
  length: number,
): Float32Array | Float64Array {
  return f64 ? new Float64Array(buffer, 0, length) : new Float32Array(buffer, 0, length);
}

/** Elements of A, B and C per matrix, and output rows per matrix, for an op. */
export function jobSizes(op: number, M: number, K: number, N: number) {
  if (op === Op.matmul) return { a: M * K, b: K * N, out: M * N, rows: M };
  if (op === Op.matmulABt) return { a: M * K, b: N * K, out: M * N, rows: M };
  return { a: M * K, b: M * N, out: K * N, rows: K }; // matmulAtB: C is [K, N]
}

/** Claim and compute chunks of the current job until none are left. */
export function runChunks(control: Int32Array, buffers: SharedBuffers): void {
  const op = control[Slot.op] as number;
  const batch = control[Slot.batch] as number;
  const M = control[Slot.M] as number;
  const K = control[Slot.K] as number;
  const N = control[Slot.N] as number;
  const accumulate = control[Slot.accumulate] === 1;
  const chunkRows = control[Slot.chunkRows] as number;
  const f64 = control[Slot.f64] === 1;
  const size = jobSizes(op, M, K, N);
  const a = sharedView(buffers.a, f64, batch * size.a);
  const b = sharedView(buffers.b, f64, batch * size.b);
  const out = sharedView(buffers.out, f64, batch * size.out);
  const totalRows = batch * size.rows;

  for (;;) {
    const start = Atomics.add(control, Slot.nextChunk, 1) * chunkRows;
    if (start >= totalRows) return;
    const end = Math.min(start + chunkRows, totalRows);
    // A chunk may span several matrices of a batch: handle each part separately.
    for (let row = start; row < end; ) {
      const m = Math.floor(row / size.rows);
      const r0 = row - m * size.rows;
      const r1 = Math.min(size.rows, end - m * size.rows);
      const am = a.subarray(m * size.a, (m + 1) * size.a);
      const bm = b.subarray(m * size.b, (m + 1) * size.b);
      const cm = out.subarray(m * size.out, (m + 1) * size.out);
      if (op === Op.matmul) matmulRows(am, bm, cm, K, N, r0, r1, accumulate);
      else if (op === Op.matmulABt) matmulABtRows(am, bm, cm, K, N, r0, r1, accumulate);
      else matmulAtBRows(am, bm, cm, M, K, N, r0, r1, accumulate);
      row = m * size.rows + r1;
    }
  }
}
