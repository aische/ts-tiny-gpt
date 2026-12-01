/**
 * A matmul backend that uses several CPU cores (issue 506, D-4, D-11).
 *
 * Matmul is ~94% of a training step (D-11), so splitting the output rows of
 * each matmul across worker threads is the big lever. The Backend interface
 * stays synchronous, so autograd and the model need no change:
 *
 *   1. the main thread copies A and B (and C when accumulating) into
 *      SharedArrayBuffers and describes the job in a shared Int32Array;
 *   2. it bumps the job generation and wakes the workers (Atomics.notify);
 *   3. all threads, the main thread included, claim chunks of output rows from
 *      a shared counter and compute them with the same loops as the CPU
 *      kernels (kernels/matmul-core.ts);
 *   4. the main thread sleeps in Atomics.wait until every worker reports done,
 *      then copies C back.
 *
 * Each output element is computed by the same operations in the same order as
 * on one thread, so results are bit-identical to `cpuBackend`. Matmuls smaller
 * than `minWork` multiply-adds run on the main thread, where waking the workers
 * would cost more than it saves.
 *
 * Node only (worker_threads, and Atomics.wait on the main thread, which
 * browsers forbid). A browser version would need Web Workers and an async API.
 */
import { availableParallelism } from 'node:os';
import { Worker } from 'node:worker_threads';
import { type Backend, cpuBackend } from '../tensor/backend';
import { checkLength, checkNoOverlap } from '../tensor/kernels/check';
import type { Data } from '../tensor/tensor';
import {
  CONTROL_SLOTS,
  jobSizes,
  Op,
  runChunks,
  type SharedBuffers,
  Slot,
  sharedView,
} from './matmul-job';

export interface WorkerBackendOptions {
  /** Threads computing each matmul, the main thread included. Default: `defaultThreads()`. */
  threads?: number;
  /** Matmuls with fewer multiply-adds than this run on the main thread alone. */
  minWork?: number;
  /** Chunks per thread and job; more chunks balance uneven cores better. */
  chunksPerThread?: number;
  /** Largest operand in bytes (address space reserved per shared buffer). Default 1 GiB. */
  maxBytes?: number;
}

/**
 * Below this many multiply-adds, one thread is faster: on an M2 Pro, 32×32×32
 * (33k) runs slower on 8 threads, 64×64×64 (262k) 3× faster (issue 506).
 */
export const DEFAULT_MIN_WORK = 1 << 17;

/**
 * All cores. Threads claim chunks of rows as they finish, so slower efficiency
 * cores still help: on an M2 Pro a training step takes 1.84 s with the 8
 * performance cores and 1.63 s with all 12 (issue 506).
 */
export function defaultThreads(): number {
  return availableParallelism();
}

type Kernel = Backend['matmul'];
type BatchedKernel = Backend['batchedMatmul'];

export interface WorkerBackend extends Backend {
  readonly threads: number;
  /** Stop the worker threads. The backend must not be used afterwards. */
  close(): Promise<void>;
}

/** Start the worker threads and return the backend once they are ready. */
export async function createWorkerBackend(
  options: WorkerBackendOptions = {},
): Promise<WorkerBackend> {
  const threads = options.threads ?? defaultThreads();
  if (!(Number.isInteger(threads) && threads >= 1)) {
    throw new RangeError(`threads must be a positive integer, got ${threads}`);
  }
  const minWork = options.minWork ?? DEFAULT_MIN_WORK;
  const chunksPerThread = options.chunksPerThread ?? 4;
  const maxBytes = options.maxBytes ?? 2 ** 30;
  const growable = () => new SharedArrayBuffer(0, { maxByteLength: maxBytes });
  const buffers = {
    control: new SharedArrayBuffer(CONTROL_SLOTS * 4),
    a: growable(),
    b: growable(),
    out: growable(),
  };
  const control = new Int32Array(buffers.control);

  const workers = await Promise.all(
    Array.from({ length: threads - 1 }, () => startWorker(buffers satisfies SharedBuffers)),
  );
  let closed = false;

  function run(
    op: number,
    a: Data,
    b: Data,
    out: Data,
    batch: number,
    M: number,
    K: number,
    N: number,
    accumulate: boolean,
  ): void {
    if (closed) throw new Error('worker backend: used after close()');
    const size = jobSizes(op, M, K, N);
    const bytes = a.BYTES_PER_ELEMENT;
    for (const [buf, n] of [
      [buffers.a, batch * size.a],
      [buffers.b, batch * size.b],
      [buffers.out, batch * size.out],
    ] as const) {
      if (n * bytes > maxBytes) {
        throw new RangeError(
          `worker backend: operand of ${n * bytes} bytes exceeds maxBytes ${maxBytes}`,
        );
      }
      if (buf.byteLength < n * bytes) buf.grow(n * bytes);
    }
    const f64 = bytes === 8;
    sharedView(buffers.a, f64, a.length).set(a);
    sharedView(buffers.b, f64, b.length).set(b);
    const shared = sharedView(buffers.out, f64, out.length);
    if (accumulate) shared.set(out);

    const totalRows = batch * size.rows;
    Atomics.store(control, Slot.op, op);
    Atomics.store(control, Slot.f64, f64 ? 1 : 0);
    Atomics.store(control, Slot.batch, batch);
    Atomics.store(control, Slot.M, M);
    Atomics.store(control, Slot.K, K);
    Atomics.store(control, Slot.N, N);
    Atomics.store(control, Slot.accumulate, accumulate ? 1 : 0);
    Atomics.store(
      control,
      Slot.chunkRows,
      Math.max(1, Math.ceil(totalRows / (threads * chunksPerThread))),
    );
    Atomics.store(control, Slot.nextChunk, 0);
    Atomics.store(control, Slot.done, 0);
    Atomics.store(control, Slot.error, 0);
    Atomics.add(control, Slot.generation, 1);
    Atomics.notify(control, Slot.generation);

    runChunks(control, buffers);
    for (let done = Atomics.load(control, Slot.done); done < workers.length; ) {
      Atomics.wait(control, Slot.done, done);
      done = Atomics.load(control, Slot.done);
    }
    if (Atomics.load(control, Slot.error) !== 0) throw new Error('worker backend: a worker failed');
    out.set(shared);
  }

  const check = (fn: string, a: Data, b: Data, out: Data, sizes: [number, number, number]) => {
    checkLength(a, sizes[0], 'A', fn);
    checkLength(b, sizes[1], 'B', fn);
    checkLength(out, sizes[2], 'out', fn);
    checkNoOverlap(out, a, 'A', fn);
    checkNoOverlap(out, b, 'B', fn);
    if (
      a.BYTES_PER_ELEMENT !== out.BYTES_PER_ELEMENT ||
      b.BYTES_PER_ELEMENT !== out.BYTES_PER_ELEMENT
    ) {
      throw new TypeError(`${fn}: operands must have the same dtype`);
    }
  };

  const single = (name: 'matmul' | 'matmulABt' | 'matmulAtB'): Kernel => {
    const op = Op[name];
    const fallback = cpuBackend[name];
    return (a, b, out, M, K, N, accumulate = false) => {
      if (workers.length === 0 || M * K * N < minWork)
        return fallback(a, b, out, M, K, N, accumulate);
      const s = jobSizes(op, M, K, N);
      check(name, a, b, out, [s.a, s.b, s.out]);
      run(op, a, b, out, 1, M, K, N, accumulate);
    };
  };
  const batched = (
    name: 'batchedMatmul' | 'batchedMatmulABt' | 'batchedMatmulAtB',
    op: number,
  ): BatchedKernel => {
    const fallback = cpuBackend[name];
    return (a, b, out, batch, M, K, N, accumulate = false) => {
      if (workers.length === 0 || batch * M * K * N < minWork) {
        return fallback(a, b, out, batch, M, K, N, accumulate);
      }
      const s = jobSizes(op, M, K, N);
      check(name, a, b, out, [batch * s.a, batch * s.b, batch * s.out]);
      run(op, a, b, out, batch, M, K, N, accumulate);
    };
  };

  return {
    name: `workers(${threads})`,
    threads,
    matmul: single('matmul'),
    matmulABt: single('matmulABt'),
    matmulAtB: single('matmulAtB'),
    batchedMatmul: batched('batchedMatmul', Op.matmul),
    batchedMatmulABt: batched('batchedMatmulABt', Op.matmulABt),
    batchedMatmulAtB: batched('batchedMatmulAtB', Op.matmulAtB),
    async close() {
      if (closed) return;
      closed = true;
      Atomics.store(control, Slot.op, Op.stop);
      Atomics.add(control, Slot.generation, 1);
      Atomics.notify(control, Slot.generation);
      await Promise.all(
        workers.map((w) => {
          w.ref(); // keep the event loop alive until the worker has exited
          return new Promise((resolve) => w.once('exit', resolve));
        }),
      );
    },
  };
}

function startWorker(buffers: SharedBuffers): Promise<Worker> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./matmul-worker.ts', import.meta.url), {
      workerData: buffers,
    });
    worker.once('error', reject);
    worker.once('message', (m) => {
      if (m !== 'ready') return reject(new Error(`matmul worker: unexpected message ${m}`));
      worker.on('message', (msg) => console.error(`matmul worker ${msg}`));
      // After adding listeners (a 'message' listener refs the worker again):
      // idle workers must not keep the process alive.
      worker.unref();
      resolve(worker);
    });
  });
}
