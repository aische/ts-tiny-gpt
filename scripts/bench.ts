/**
 * Benchmarks.
 *
 *   pnpm bench kernels [--backends cpu,workers,wasm]
 *                         matmul throughput (GFLOP/s) on the shapes of one training step
 *   pnpm bench model [--batch 1,8,16] [--vocab 2000,4000,8000] [--iters 2] [--backends cpu]
 *                         full training steps at T = 128: forward, backward, optimizer
 *   pnpm bench accuracy [--backends wasm] [--steps 50]
 *                         one training step's logits and gradients against the CPU backend,
 *                         then the loss over `steps` training steps on each backend
 *
 * Backends: cpu (one thread), workers or workers:N (worker threads, all cores by
 * default; bit-identical to cpu), wasm (WebAssembly SIMD, one thread, issue 902).
 * --threads 1,8 is the older spelling of --backends cpu,workers:8.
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
import { createWasmBackend } from '../src/tensor/wasm/backend';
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

/** Backend names from --backends, or from the older --threads (1 = cpu, n = workers:n). */
function backendList(values: { backends?: string | undefined; threads?: string | undefined }) {
  if (values.backends) return values.backends.split(',');
  return (values.threads ?? '1').split(',').map((t) => (t === '1' ? 'cpu' : `workers:${t}`));
}

/** A backend by name: cpu, wasm, workers (all cores) or workers:N. */
async function backendFor(spec: string, minWork?: number) {
  if (spec === 'cpu')
    return { label: 'cpu', backend: cpuBackend as Backend, close: async () => {} };
  if (spec === 'wasm')
    return { label: 'wasm', backend: createWasmBackend(), close: async () => {} };
  const m = /^workers(?::(\d+))?$/.exec(spec);
  if (!m) throw new Error(`unknown backend "${spec}" (cpu, wasm, workers, workers:N)`);
  const backend = await createWorkerBackend({
    ...(m[1] ? { threads: Number(m[1]) } : {}),
    ...(minWork !== undefined ? { minWork } : {}),
  });
  return {
    label: `workers:${backend.threads}`,
    backend: backend as Backend,
    close: () => backend.close(),
  };
}

async function benchKernels(args: string[]) {
  const { values } = parseArgs({
    args,
    options: { threads: { type: 'string' }, backends: { type: 'string' } },
  });
  const specs = backendList(values);
  const rng = new Rng('bench');
  const random = (n: number) => Float32Array.from({ length: n }, () => rng.normal());
  const backends = [];
  for (const spec of specs) backends.push(await backendFor(spec, 0));
  console.log(
    `matmul kernels, f32, GFLOP/s (×speed-up over the first backend): ${backends.map((b) => b.label).join(', ')}\n`,
  );
  console.log(
    `${'case'.padEnd(28)}${'variant'.padEnd(11)}${'[batch×]M×K×N'.padEnd(18)}${backends.map((b) => b.label.padStart(16)).join('')}`,
  );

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
      threads: { type: 'string' },
      backends: { type: 'string' },
    },
  });
  const specs = backendList(values);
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
      'backend',
      'forward',
      'backward',
      'optim',
      'step',
      'GFLOP/s',
      'tok/s',
      'RSS',
      'estimate',
    ]
      .map((h, i) => (i < 2 ? h.padEnd(8) : i === 2 ? h.padEnd(12) : h.padStart(10)))
      .join(''),
  );

  for (const spec of specs) {
    const { label, backend, close } = await backendFor(spec);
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
          `${String(V).padEnd(8)}${String(B).padEnd(8)}${label.padEnd(12)}${cells.map((c) => c.padStart(10)).join('')}`,
        );
      }
    }
    setBackend(cpuBackend);
    await close();
  }
}

/**
 * How far another backend's numbers drift from the CPU backend's: one
 * training step of the spec model (vocab 4,000, B = 8), then `steps` steps
 * of training from the same initialization on the same batches.
 */
async function benchAccuracy(args: string[]) {
  const { values } = parseArgs({
    args,
    options: {
      backends: { type: 'string', default: 'wasm' },
      steps: { type: 'string', default: '50' },
    },
  });
  const steps = Number(values.steps);
  const config = withVocab(DEFAULT_CONFIG, 4000);
  const T = config.nCtx;
  const B = 8;
  const batchFor = (step: number) => {
    const rng = new Rng(`accuracy-${step}`);
    // Learnable data: each sequence counts up from a random start.
    const starts = Array.from({ length: B }, () => rng.int(config.vocabSize));
    const ids = Int32Array.from(
      { length: B * T },
      (_, i) => ((starts[Math.floor(i / T)] as number) + (i % T)) % 4000,
    );
    const targets = ids.map((v) => (v + 1) % 4000);
    return { ids, targets };
  };
  const run = (backend: Backend) => {
    setBackend(backend);
    try {
      const model = new GPT(config, { seed: 'accuracy' });
      const opt = new AdamW(defaultParamGroups(model, 0.1), { lr: 1e-3 });
      const first = batchFor(0);
      const out = model.forward(first.ids, { B, T, targets: first.targets });
      backward(out.loss as Tensor);
      const logits = Float32Array.from(out.logits.data);
      const grads = model.parameters().map((p) => Float32Array.from(p.grad?.data ?? []));
      opt.zeroGrad();
      const losses: number[] = [];
      for (let s = 0; s < steps; s++) {
        const { ids, targets } = batchFor(s);
        const { loss } = model.forward(ids, { B, T, targets });
        losses.push((loss as Tensor).item());
        backward(loss as Tensor);
        clipGradNorm(model.parameters(), 1);
        opt.step();
        opt.zeroGrad();
      }
      return { logits, grads, losses };
    } finally {
      setBackend(cpuBackend);
    }
  };
  /** Largest |x − y| relative to the largest |x|. */
  const rel = (x: Float32Array, y: Float32Array) => {
    let d = 0;
    let m = 0;
    for (let i = 0; i < x.length; i++) {
      d = Math.max(d, Math.abs((x[i] as number) - (y[i] as number)));
      m = Math.max(m, Math.abs(x[i] as number));
    }
    return d / (m || 1);
  };
  console.log(`deviation from the cpu backend (spec model, vocab 4000, B = ${B}, T = ${T})\n`);
  const reference = run(cpuBackend);
  for (const spec of values.backends.split(',')) {
    const { label, backend, close } = await backendFor(spec);
    const r = run(backend);
    await close();
    const gradDev = Math.max(...reference.grads.map((g, i) => rel(g, r.grads[i] as Float32Array)));
    const at = (s: number) =>
      `${(reference.losses[s] as number).toFixed(5)} vs ${(r.losses[s] as number).toFixed(5)}`;
    console.log(
      `${label}: logits max rel. deviation ${rel(reference.logits, r.logits).toExponential(2)}, gradients (worst parameter) ${gradDev.toExponential(2)}`,
    );
    console.log(
      `  loss at step 1: ${at(0)} · step ${Math.ceil(steps / 2)}: ${at(Math.ceil(steps / 2) - 1)} · step ${steps}: ${at(steps - 1)}`,
    );
    const maxLossDiff = Math.max(
      ...r.losses.map((l, s) => Math.abs(l - (reference.losses[s] as number))),
    );
    console.log(`  largest loss difference over ${steps} steps: ${maxLossDiff.toExponential(2)}`);
  }
}

const [command, ...rest] = process.argv.slice(2);
if (command === 'kernels') {
  await benchKernels(rest);
} else if (command === 'model') {
  await benchModel(rest);
} else if (command === 'accuracy') {
  await benchAccuracy(rest);
} else {
  console.error(
    'Usage: pnpm bench kernels [--backends cpu,workers,wasm] | model [--batch 1,8,16] [--vocab 2000,4000,8000] [--iters 2] [--backends cpu] | accuracy [--backends wasm] [--steps 50]',
  );
  process.exitCode = 1;
}
