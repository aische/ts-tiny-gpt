/**
 * Benchmarks.
 *
 *   pnpm bench kernels [--threads 1,8]
 *                         matmul throughput (GFLOP/s) on the shapes of one training step,
 *                         for each thread count (1 = CPU backend, more = worker threads)
 *   pnpm bench model [--batch 1,8,16] [--vocab 2000,4000,8000] [--iters 2] [--threads 1,8]
 *                         full training steps at T = 128: forward, backward, optimizer
 */
import { parseArgs } from 'node:util';
import { backward } from '../src/autograd/graph';
import { DEFAULT_CONFIG, estimateFlops, estimateMemory, withVocab } from '../src/model/config';
import { GPT } from '../src/model/gpt';
import { defaultParamGroups } from '../src/nn/module';
import { createWorkerBackend } from '../src/node/matmul-workers';
import { AdamW } from '../src/optim/adamw';
import { clipGradNorm } from '../src/optim/clip';
import { type Backend, cpuBackend, setBackend } from '../src/tensor/backend';
import type { Tensor } from '../src/tensor/tensor';
import { bench } from '../src/util/bench';
import { Rng } from '../src/util/rng';

type Variant = 'matmul' | 'matmulABt' | 'matmulAtB';

interface Case {
  label: string;
  variant: Variant;
  /** Independent products computed at once (attention: batch × heads). */
  batch?: number;
  M: number;
  K: number;
  N: number;
}

/**
 * Rows = 2,048 tokens (batch 16 × 128), the spec model (d = 128, d_ff = 512)
 * and an 8,000-token vocabulary: the matmuls of one training step (D-11).
 * The first rows are small products, to find where threads stop paying off.
 */
const CASES: Case[] = [
  { label: 'tiny', variant: 'matmul', M: 32, K: 32, N: 32 },
  { label: 'small', variant: 'matmul', M: 64, K: 64, N: 64 },
  { label: 'medium', variant: 'matmul', M: 128, K: 64, N: 128 },
  { label: 'small square-ish', variant: 'matmul', M: 128, K: 128, N: 512 },
  { label: 'QKV projection', variant: 'matmul', M: 2048, K: 128, N: 384 },
  { label: 'MLP in', variant: 'matmul', M: 2048, K: 128, N: 512 },
  { label: 'MLP out', variant: 'matmul', M: 2048, K: 512, N: 128 },
  { label: 'MLP in, dX = dY·Wᵀ', variant: 'matmulABt', M: 2048, K: 512, N: 128 },
  { label: 'MLP in, dW = Xᵀ·dY', variant: 'matmulAtB', M: 2048, K: 128, N: 512 },
  { label: 'attention scores q·kᵀ', variant: 'matmulABt', batch: 64, M: 128, K: 32, N: 128 },
  { label: 'attention dv = Pᵀ·dO', variant: 'matmulAtB', batch: 64, M: 128, K: 128, N: 32 },
  { label: 'LM head, logits = h·wteᵀ', variant: 'matmulABt', M: 2048, K: 128, N: 8000 },
  { label: 'LM head, dh = dlogits·wte', variant: 'matmul', M: 2048, K: 8000, N: 128 },
  { label: 'LM head, dwte = dlogitsᵀ·h', variant: 'matmulAtB', M: 2048, K: 8000, N: 128 },
];

const BATCHED = {
  matmul: 'batchedMatmul',
  matmulABt: 'batchedMatmulABt',
  matmulAtB: 'batchedMatmulAtB',
} as const;

/** "1,8" → [1, 8]; 1 thread means the plain CPU backend. */
const threadList = (value: string) => value.split(',').map(Number);

/** The backend for a thread count: cpu for 1, workers otherwise (all matmuls threaded). */
async function backendFor(threads: number, minWork?: number) {
  if (threads === 1) return { backend: cpuBackend as Backend, close: async () => {} };
  const backend = await createWorkerBackend({
    threads,
    ...(minWork !== undefined ? { minWork } : {}),
  });
  return { backend: backend as Backend, close: () => backend.close() };
}

async function benchKernels(args: string[]) {
  const { values } = parseArgs({ args, options: { threads: { type: 'string', default: '1' } } });
  const threads = threadList(values.threads);
  const rng = new Rng('bench');
  const random = (n: number) => Float32Array.from({ length: n }, () => rng.normal());
  console.log(
    `matmul kernels, f32, GFLOP/s (×speed-up over 1 thread) for ${threads.join(', ')} threads\n`,
  );
  console.log(
    `${'case'.padEnd(28)}${'variant'.padEnd(11)}${'[batch×]M×K×N'.padEnd(18)}${threads.map((t) => `${t} thr`.padStart(16)).join('')}`,
  );
  const backends = await Promise.all(threads.map((t) => backendFor(t, 0)));

  for (const { label, variant, batch = 1, M, K, N } of CASES) {
    const [aLen, bLen, outLen] =
      variant === 'matmul'
        ? [M * K, K * N, M * N]
        : variant === 'matmulABt'
          ? [M * K, N * K, M * N]
          : [M * K, M * N, K * N];
    const a = random(batch * aLen);
    const b = random(batch * bLen);
    const out = new Float32Array(batch * outLen);
    const flops = 2 * batch * M * K * N;
    const cells: string[] = [];
    let base = 0;
    for (const { backend } of backends) {
      const run =
        batch > 1
          ? () => backend[BATCHED[variant]](a, b, out, batch, M, K, N)
          : () => backend[variant](a, b, out, M, K, N);
      const r = bench(label, run, {
        warmup: 1,
        iters: flops > 1e9 ? 3 : flops > 1e7 ? 10 : 200,
      });
      const gflops = flops / (r.p50Ms / 1000) / 1e9;
      base ||= gflops;
      cells.push(`${gflops.toFixed(2)} (×${(gflops / base).toFixed(1)})`.padStart(16));
    }
    const shape = `${batch > 1 ? `${batch}×` : ''}${M}×${K}×${N}`;
    console.log(`${label.padEnd(28)}${variant.padEnd(11)}${shape.padEnd(18)}${cells.join('')}`);
  }
  for (const { close } of backends) await close();
}

const MiB = 2 ** 20;
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)] as number;

/** Time full training steps of the spec model (T = 128) for each batch size and vocabulary. */
async function benchModel(args: string[]) {
  const { values } = parseArgs({
    args,
    options: {
      batch: { type: 'string', default: '1,8,16' },
      vocab: { type: 'string', default: '2000,4000,8000' },
      iters: { type: 'string', default: '2' },
      threads: { type: 'string', default: '1' },
    },
  });
  const threads = threadList(values.threads);
  const batches = values.batch.split(',').map(Number);
  const vocabs = values.vocab.split(',').map(Number);
  const iters = Number(values.iters);
  const T = DEFAULT_CONFIG.nCtx;
  console.log(
    `training steps of the spec model, T = ${T}, f32, median of ${iters} after 1 warm-up\n`,
  );
  console.log(
    [
      'vocab',
      'B',
      'threads',
      'forward',
      'backward',
      'optim',
      'step',
      'GFLOP/s',
      'tok/s',
      'RSS',
      'estimate',
    ]
      .map((h, i) => (i < 3 ? h.padEnd(8) : h.padStart(10)))
      .join(''),
  );

  for (const threadCount of threads) {
    const { backend, close } = await backendFor(threadCount);
    setBackend(backend);
    for (const V of vocabs) {
      const config = withVocab(DEFAULT_CONFIG, V);
      const model = new GPT(config, { seed: 'bench' });
      const opt = new AdamW(defaultParamGroups(model, 0.1), { lr: 3e-4 });
      for (const B of batches) {
        const rng = new Rng(`bench-${V}-${B}`);
        const ids = Int32Array.from({ length: B * T }, () => rng.int(V));
        const targets = Int32Array.from({ length: B * T }, () => rng.int(V));
        const times = { forward: [] as number[], backward: [] as number[], optim: [] as number[] };
        let peakRss = 0;
        for (let i = 0; i <= iters; i++) {
          const t0 = performance.now();
          const { loss } = model.forward(ids, { B, T, targets });
          const t1 = performance.now();
          peakRss = Math.max(peakRss, process.memoryUsage().rss); // activations are alive now
          backward(loss as Tensor);
          const t2 = performance.now();
          clipGradNorm(model.parameters(), 1);
          opt.step();
          opt.zeroGrad();
          const t3 = performance.now();
          if (i === 0) continue; // warm-up
          times.forward.push(t1 - t0);
          times.backward.push(t2 - t1);
          times.optim.push(t3 - t2);
        }
        const f = median(times.forward);
        const b = median(times.backward);
        const o = median(times.optim);
        const step = f + b + o;
        const gflops = estimateFlops(config, B, T).trainingStep / (step / 1000) / 1e9;
        const cells = [
          `${(f / 1000).toFixed(2)} s`,
          `${(b / 1000).toFixed(2)} s`,
          `${(o / 1000).toFixed(2)} s`,
          `${(step / 1000).toFixed(2)} s`,
          gflops.toFixed(2),
          Math.round((B * T) / (step / 1000)).toLocaleString('en'),
          `${Math.round(peakRss / MiB)} MiB`,
          `${Math.round(estimateMemory(config, B, T).total / MiB)} MiB`,
        ];
        console.log(
          `${String(V).padEnd(8)}${String(B).padEnd(8)}${String(threadCount).padEnd(8)}${cells.map((c) => c.padStart(10)).join('')}`,
        );
      }
    }
    setBackend(cpuBackend);
    await close();
  }
}

const [command, ...rest] = process.argv.slice(2);
if (command === 'kernels') {
  await benchKernels(rest);
} else if (command === 'model') {
  await benchModel(rest);
} else {
  console.error(
    'Usage: pnpm bench kernels [--threads 1,8] | pnpm bench model [--batch 1,8,16] [--vocab 2000,4000,8000] [--iters 2] [--threads 1,8]',
  );
  process.exitCode = 1;
}
