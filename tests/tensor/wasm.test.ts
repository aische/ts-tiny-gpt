import { readFile } from 'node:fs/promises';
import { describe, expect, it } from 'vitest';
import { compileWasm, MODULE, moduleSource } from '../../scripts/build-wasm';
import { backward } from '../../src/autograd/graph';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { type Backend, cpuBackend, setBackend } from '../../src/tensor/backend';
import type { Tensor } from '../../src/tensor/tensor';
import { createWasmBackend, wasmSimdSupported } from '../../src/tensor/wasm/backend';
import { Rng } from '../../src/util/rng';

const wasm = createWasmBackend();
const rng = new Rng('wasm');
const random = (n: number, f64 = false) =>
  f64
    ? Float64Array.from({ length: n }, () => rng.normal())
    : Float32Array.from({ length: n }, () => rng.normal());

type Op = 'matmul' | 'matmulABt' | 'matmulAtB';
const BATCHED = {
  matmul: 'batchedMatmul',
  matmulABt: 'batchedMatmulABt',
  matmulAtB: 'batchedMatmulAtB',
} as const;
const sizes = (op: Op, M: number, K: number, N: number) =>
  op === 'matmul'
    ? { a: M * K, b: K * N, out: M * N }
    : op === 'matmulABt'
      ? { a: M * K, b: N * K, out: M * N }
      : { a: M * K, b: M * N, out: K * N };

/**
 * Σ_k |a·b| for every output element (an f32 rounding bound scales with it).
 * Computed with the CPU kernels on absolute values, in f64.
 */
function absSums(
  op: Op,
  a: Float32Array,
  b: Float32Array,
  batch: number,
  M: number,
  K: number,
  N: number,
) {
  const s = sizes(op, M, K, N);
  const out = new Float64Array(batch * s.out);
  cpuBackend[BATCHED[op]](
    Float64Array.from(a, Math.abs),
    Float64Array.from(b, Math.abs),
    out,
    batch,
    M,
    K,
    N,
  );
  return out;
}

function compare(op: Op, batch: number, M: number, K: number, N: number, accumulate: boolean) {
  const s = sizes(op, M, K, N);
  const a = random(batch * s.a) as Float32Array;
  const b = random(batch * s.b) as Float32Array;
  const start = random(batch * s.out) as Float32Array;
  const cpu = Float32Array.from(start);
  const got = Float32Array.from(start);
  const run = (backend: Backend, out: Float32Array) =>
    batch === 1
      ? backend[op](a, b, out, M, K, N, accumulate)
      : backend[BATCHED[op]](a, b, out, batch, M, K, N, accumulate);
  run(cpuBackend, cpu);
  run(wasm, got);
  const bound = absSums(op, a, b, batch, M, K, N);
  let worst = 0;
  for (let i = 0; i < cpu.length; i++) {
    const allowed = 1e-6 * ((bound[i] as number) + (accumulate ? Math.abs(start[i] as number) : 0));
    worst = Math.max(worst, Math.abs((got[i] as number) - (cpu[i] as number)) / (allowed || 1));
  }
  return worst; // ≤ 1 means within 1e-6 · Σ|a·b|
}

describe('WebAssembly SIMD backend', () => {
  it('is supported here, and the embedded module is a fresh compile of wasm/matmul.ts', async () => {
    expect(wasmSimdSupported()).toBe(true);
    const fresh = moduleSource(await compileWasm());
    expect(await readFile(MODULE, 'utf8')).toBe(fresh);
  });

  it('agrees with the CPU kernels to f32 rounding: every variant and awkward shapes', () => {
    const shapes = [
      [1, 1, 1],
      [3, 5, 7],
      [4, 1, 8],
      [5, 9, 13],
      [8, 16, 8],
      [17, 33, 19],
      [64, 128, 96],
      [130, 64, 257],
    ] as const;
    for (const op of ['matmul', 'matmulABt', 'matmulAtB'] as const)
      for (const [M, K, N] of shapes)
        for (const accumulate of [false, true])
          expect(
            compare(op, 1, M, K, N, accumulate),
            `${op} ${M}×${K}×${N} ${accumulate}`,
          ).toBeLessThanOrEqual(1);
  });

  it('agrees for batched products (attention shapes and odd sizes)', () => {
    for (const op of ['matmul', 'matmulABt', 'matmulAtB'] as const) {
      expect(compare(op, 6, 16, 8, 16, false)).toBeLessThanOrEqual(1);
      expect(compare(op, 3, 7, 5, 9, true)).toBeLessThanOrEqual(1);
    }
  });

  it('runs f64 operands on the CPU kernels (bit-identical), and checks sizes like them', () => {
    const a = random(6 * 4, true);
    const b = random(4 * 5, true);
    const x = new Float64Array(30);
    const y = new Float64Array(30);
    cpuBackend.matmul(a, b, x, 6, 4, 5);
    wasm.matmul(a, b, y, 6, 4, 5);
    expect(Array.from(y)).toEqual(Array.from(x));
    expect(() =>
      wasm.matmul(
        random(5) as Float32Array,
        random(20) as Float32Array,
        new Float32Array(30),
        6,
        4,
        5,
      ),
    ).toThrow();
    const buf = new Float32Array(64);
    expect(() =>
      wasm.matmul(buf.subarray(0, 16), random(16) as Float32Array, buf.subarray(8, 24), 4, 4, 4),
    ).toThrow(/overlap/);
  });

  it('grows its memory for larger operands and keeps working for small ones after', () => {
    expect(compare('matmulABt', 1, 512, 128, 2000, false)).toBeLessThanOrEqual(1);
    expect(compare('matmul', 1, 3, 3, 3, true)).toBeLessThanOrEqual(1);
  });

  it('a model forward and backward pass agrees with the CPU backend to about 1e-5', () => {
    const model = new GPT(withVocab(TEST_TINY_CONFIG, 100), { seed: 'wasm-model' });
    const ids = Int32Array.from({ length: 2 * 16 }, (_, i) => (i * 7) % 100);
    const targets = Int32Array.from({ length: 2 * 16 }, (_, i) => (i * 7 + 3) % 100);
    const pass = (backend: Backend) => {
      setBackend(backend);
      try {
        for (const p of model.parameters()) p.grad = null;
        const { logits, loss } = model.forward(ids, { B: 2, T: 16, targets });
        backward(loss as Tensor);
        return {
          logits: Float32Array.from(logits.data),
          loss: (loss as Tensor).item(),
          grads: model.parameters().map((p) => Float32Array.from(p.grad?.data ?? [])),
        };
      } finally {
        setBackend(cpuBackend);
      }
    };
    const cpu = pass(cpuBackend);
    const got = pass(wasm);
    const relMax = (x: Float32Array, y: Float32Array) => {
      let d = 0;
      let s = 0;
      for (let i = 0; i < x.length; i++) {
        d = Math.max(d, Math.abs((x[i] as number) - (y[i] as number)));
        s = Math.max(s, Math.abs(x[i] as number));
      }
      return d / (s || 1);
    };
    expect(Math.abs(got.loss - cpu.loss)).toBeLessThan(1e-5);
    expect(relMax(got.logits, cpu.logits)).toBeLessThan(1e-5);
    cpu.grads.forEach((g, i) => {
      expect(relMax(got.grads[i] as Float32Array, g), `grad ${i}`).toBeLessThan(1e-4);
    });
  });
});
