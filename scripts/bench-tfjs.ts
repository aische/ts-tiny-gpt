/**
 * TensorFlow.js as an external reference for the matmul kernels (issue 902):
 * GFLOP/s of tf.matMul on the same shapes as `pnpm bench kernels`, on the
 * tfjs CPU backend (plain JS) and the tfjs WASM backend (XNNPACK, SIMD), and
 * how far its results are from our CPU kernel.
 *
 *   pnpm bench:tfjs [--threads 1,12]
 *
 * Benchmark only: TensorFlow.js is a dev dependency, never used by the model.
 */
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import '@tensorflow/tfjs-backend-cpu';
import { setThreadsCount, setWasmPaths } from '@tensorflow/tfjs-backend-wasm';
import * as tf from '@tensorflow/tfjs-core';
import { cpuBackend } from '../src/tensor/backend';
import { bench } from '../src/util/bench';
import { Rng } from '../src/util/rng';

const { values } = parseArgs({ options: { threads: { type: 'string', default: '1' } } });
const CASES = [
  { label: 'MLP in', M: 2048, K: 128, N: 512, tb: false },
  { label: 'MLP out', M: 2048, K: 512, N: 128, tb: false },
  { label: 'LM head, logits = h·wteᵀ', M: 2048, K: 128, N: 8000, tb: true },
  { label: 'LM head, dh = dlogits·wte', M: 2048, K: 8000, N: 128, tb: false },
];

setWasmPaths(`${join(import.meta.dirname, '../node_modules/@tensorflow/tfjs-backend-wasm/dist')}/`);
const rng = new Rng('tfjs');
const random = (n: number) => Float32Array.from({ length: n }, () => rng.normal());
const data = CASES.map(({ M, K, N, tb }) => ({ a: random(M * K), b: random(tb ? N * K : K * N) }));

const targets: { name: string; setup: () => Promise<void> }[] = [
  { name: 'tfjs-cpu', setup: async () => void (await tf.setBackend('cpu')) },
  ...values.threads.split(',').map((t) => ({
    name: `tfjs-wasm:${t}`,
    setup: async () => {
      setThreadsCount(Number(t));
      await tf.setBackend('wasm');
    },
  })),
];
console.log('tf.matMul, f32, GFLOP/s, and max relative deviation from our CPU kernel\n');
for (const target of targets) {
  await target.setup();
  await tf.ready();
  for (const [i, { label, M, K, N, tb }] of CASES.entries()) {
    const { a, b } = data[i] as { a: Float32Array; b: Float32Array };
    const ta = tf.tensor2d(a, [M, K]);
    const tbT = tf.tensor2d(b, tb ? [N, K] : [K, N]);
    const run = () => {
      const c = tf.matMul(ta, tbT, false, tb);
      const out = c.dataSync() as Float32Array;
      c.dispose();
      return out;
    };
    const flops = 2 * M * K * N;
    const r = bench(label, run, { warmup: 1, iters: flops > 1e9 ? 3 : 10 });
    const got = run();
    const ref = new Float32Array(M * N);
    (tb ? cpuBackend.matmulABt : cpuBackend.matmul)(a, b, ref, M, K, N);
    let d = 0;
    let m = 0;
    for (let j = 0; j < ref.length; j++) {
      d = Math.max(d, Math.abs((got[j] as number) - (ref[j] as number)));
      m = Math.max(m, Math.abs(ref[j] as number));
    }
    console.log(
      `${target.name.padEnd(14)}${label.padEnd(28)}${`${M}×${K}×${N}`.padEnd(16)}${(flops / (r.p50Ms / 1000) / 1e9).toFixed(2).padStart(8)} GFLOP/s   dev ${(d / m).toExponential(2)}`,
    );
    ta.dispose();
    tbT.dispose();
  }
}
