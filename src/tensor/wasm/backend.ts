/**
 * A matmul backend running WebAssembly SIMD kernels (issue 902, D-4).
 *
 * The kernels (wasm/matmul.ts, compiled by `pnpm build:wasm`) compute f32
 * products four lanes at a time with register blocking. Operands are copied
 * into the module's memory, multiplied there and the result copied back, so
 * the Backend interface stays synchronous and nothing else changes. A·Bᵀ and
 * Aᵀ·B transpose one operand inside the module, then use the same kernel.
 *
 * Results are not bit-identical to `cpuBackend`: products are rounded to f32
 * before they are added, and A·Bᵀ sums in f32 where the CPU kernel sums in
 * f64. The differences are a few f32 ulps (see tests/tensor/wasm.test.ts).
 * f64 operands (only gradient checks use them) run on the CPU kernels.
 *
 * Isomorphic: WebAssembly and atob exist in Node and in browsers.
 */
import { type Backend, cpuBackend } from '../backend';
import { checkLength, checkNoOverlap } from '../kernels/check';
import type { Data } from '../tensor';
import { MATMUL_WASM_BASE64 } from './matmul-module';

/**
 * The WebAssembly API, declared here because the core's TypeScript libraries
 * (ES2024, no DOM) leave it out, although Node and browsers both provide it.
 */
interface WasmMemory {
  readonly buffer: ArrayBuffer;
  grow(pages: number): number;
}
interface WasmApi {
  Module: new (bytes: Uint8Array) => object;
  Instance: new (module: object, imports: object) => { exports: unknown };
}
const WA = (globalThis as unknown as { WebAssembly?: WasmApi }).WebAssembly;

interface Exports {
  memory: WasmMemory;
  gemmBatched(
    a: number,
    b: number,
    c: number,
    batch: number,
    M: number,
    K: number,
    N: number,
    accumulate: number,
  ): void;
  transposeBatched(src: number, dst: number, batch: number, R: number, C: number): void;
}

const PAGE = 65536;
/** Operands start here, above the module's (tiny) static data. */
const BASE = PAGE;

function decode(base64: string): Uint8Array {
  const text = atob(base64);
  return Uint8Array.from(text, (ch) => ch.charCodeAt(0));
}

let compiled: object | null = null;

/** Whether this JavaScript engine runs WebAssembly SIMD (all current browsers and Node do). */
export function wasmSimdSupported(): boolean {
  try {
    if (!WA) return false;
    compiled ??= new WA.Module(decode(MATMUL_WASM_BASE64));
    return true;
  } catch {
    return false;
  }
}

type Op = 'matmul' | 'matmulABt' | 'matmulAtB';

export function createWasmBackend(): Backend {
  if (!wasmSimdSupported()) throw new Error('WebAssembly SIMD is not supported here');
  const instance = new (WA as WasmApi).Instance(compiled as object, {});
  const wasm = instance.exports as unknown as Exports;

  /** Make the module's memory at least `bytes` long (beyond BASE). */
  const reserve = (bytes: number) => {
    const need = BASE + bytes;
    const have = wasm.memory.buffer.byteLength;
    if (need > have) wasm.memory.grow(Math.ceil((need - have) / PAGE));
  };
  const view = (ptr: number, length: number) => new Float32Array(wasm.memory.buffer, ptr, length);

  function run(
    op: Op,
    a: Data,
    b: Data,
    out: Data,
    batch: number,
    M: number,
    K: number,
    N: number,
    accumulate: boolean,
  ): void {
    const aSize = batch * M * K;
    const bSize = batch * (op === 'matmulAtB' ? M * N : K * N);
    const outSize = batch * (op === 'matmulAtB' ? K * N : M * N);
    // Layout: [A][B][C][scratch for the transposed operand].
    const pa = BASE;
    const pb = pa + aSize * 4;
    const pc = pb + bSize * 4;
    const ps = pc + outSize * 4;
    const scratch = op === 'matmulABt' ? bSize : op === 'matmulAtB' ? aSize : 0;
    reserve((aSize + bSize + outSize + scratch) * 4);
    if (op === 'matmul') {
      view(pa, aSize).set(a);
      view(pb, bSize).set(b);
    } else if (op === 'matmulABt') {
      // B is [N, K]: transpose each to [K, N].
      view(pa, aSize).set(a);
      view(ps, bSize).set(b);
      wasm.transposeBatched(ps, pb, batch, N, K);
    } else {
      // A is [M, K]: transpose each to [K, M]; C[K, N] = Aᵀ · B.
      view(ps, aSize).set(a);
      wasm.transposeBatched(ps, pa, batch, M, K);
      view(pb, bSize).set(b);
    }
    if (accumulate) view(pc, outSize).set(out);
    if (op === 'matmulAtB') wasm.gemmBatched(pa, pb, pc, batch, K, M, N, accumulate ? 1 : 0);
    else wasm.gemmBatched(pa, pb, pc, batch, M, K, N, accumulate ? 1 : 0);
    out.set(view(pc, outSize));
  }

  const sizes = (op: Op, M: number, K: number, N: number): [number, number, number] =>
    op === 'matmul'
      ? [M * K, K * N, M * N]
      : op === 'matmulABt'
        ? [M * K, N * K, M * N]
        : [M * K, M * N, K * N];

  const check = (fn: string, a: Data, b: Data, out: Data, s: [number, number, number]) => {
    checkLength(a, s[0], 'A', fn);
    checkLength(b, s[1], 'B', fn);
    checkLength(out, s[2], 'out', fn);
    checkNoOverlap(out, a, 'A', fn);
    checkNoOverlap(out, b, 'B', fn);
  };
  const f32 = (...xs: Data[]) => xs.every((x) => x instanceof Float32Array);

  const single =
    (op: Op): Backend['matmul'] =>
    (a, b, out, M, K, N, accumulate = false) => {
      if (!f32(a, b, out)) return cpuBackend[op](a, b, out, M, K, N, accumulate);
      check(op, a, b, out, sizes(op, M, K, N));
      run(op, a, b, out, 1, M, K, N, accumulate);
    };
  const batched =
    (
      op: Op,
      name: 'batchedMatmul' | 'batchedMatmulABt' | 'batchedMatmulAtB',
    ): Backend['batchedMatmul'] =>
    (a, b, out, batch, M, K, N, accumulate = false) => {
      if (!f32(a, b, out)) return cpuBackend[name](a, b, out, batch, M, K, N, accumulate);
      const [sa, sb, sc] = sizes(op, M, K, N);
      check(name, a, b, out, [batch * sa, batch * sb, batch * sc]);
      run(op, a, b, out, batch, M, K, N, accumulate);
    };

  return {
    name: 'wasm-simd',
    matmul: single('matmul'),
    matmulABt: single('matmulABt'),
    matmulAtB: single('matmulAtB'),
    batchedMatmul: batched('matmul', 'batchedMatmul'),
    batchedMatmulABt: batched('matmulABt', 'batchedMatmulABt'),
    batchedMatmulAtB: batched('matmulAtB', 'batchedMatmulAtB'),
  };
}
