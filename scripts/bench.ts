/**
 * Benchmarks.
 *
 *   pnpm bench kernels    matmul throughput (GFLOP/s) on the shapes of one training step
 *   pnpm bench model [--batch 1,8,16] [--vocab 2000,4000,8000] [--iters 2]
 *                         full training steps at T = 128: forward, backward, optimizer
 */
import { parseArgs } from 'node:util';
import { backward } from '../src/autograd/graph';
import { DEFAULT_CONFIG, estimateFlops, estimateMemory, withVocab } from '../src/model/config';
import { GPT } from '../src/model/gpt';
import { defaultParamGroups } from '../src/nn/module';
import { AdamW } from '../src/optim/adamw';
import { clipGradNorm } from '../src/optim/clip';
import { matmul, matmulABt, matmulAtB } from '../src/tensor/kernels/matmul';
import type { Tensor } from '../src/tensor/tensor';
import { bench } from '../src/util/bench';
import { Rng } from '../src/util/rng';

type Variant = 'matmul' | 'matmulABt' | 'matmulAtB';

interface Case {
  label: string;
  variant: Variant;
  M: number;
  K: number;
  N: number;
}

/**
 * Rows = 2,048 tokens (batch 16 × 128), the spec model (d = 128, d_ff = 512)
 * and an 8,000-token vocabulary: the matmuls of one training step (D-11).
 */
const CASES: Case[] = [
  { label: 'small square-ish', variant: 'matmul', M: 128, K: 128, N: 512 },
  { label: 'QKV projection', variant: 'matmul', M: 2048, K: 128, N: 384 },
  { label: 'MLP in', variant: 'matmul', M: 2048, K: 128, N: 512 },
  { label: 'MLP out', variant: 'matmul', M: 2048, K: 512, N: 128 },
  { label: 'MLP in, dX = dY·Wᵀ', variant: 'matmulABt', M: 2048, K: 512, N: 128 },
  { label: 'MLP in, dW = Xᵀ·dY', variant: 'matmulAtB', M: 2048, K: 128, N: 512 },
  { label: 'LM head, logits = h·wteᵀ', variant: 'matmulABt', M: 2048, K: 128, N: 8000 },
  { label: 'LM head, dh = dlogits·wte', variant: 'matmul', M: 2048, K: 8000, N: 128 },
  { label: 'LM head, dwte = dlogitsᵀ·h', variant: 'matmulAtB', M: 2048, K: 8000, N: 128 },
];

const KERNELS = { matmul, matmulABt, matmulAtB };

function benchKernels() {
  const rng = new Rng('bench');
  const random = (n: number) => Float32Array.from({ length: n }, () => rng.normal());
  console.log('matmul kernels, f32, single thread\n');
  console.log(
    `${'case'.padEnd(30)}${'variant'.padEnd(11)}${'M×K×N'.padEnd(18)}${'ms'.padStart(9)}${'GFLOP/s'.padStart(10)}`,
  );

  for (const { label, variant, M, K, N } of CASES) {
    const [aLen, bLen, outLen] =
      variant === 'matmul'
        ? [M * K, K * N, M * N]
        : variant === 'matmulABt'
          ? [M * K, N * K, M * N]
          : [M * K, M * N, K * N];
    const a = random(aLen);
    const b = random(bLen);
    const out = new Float32Array(outLen);
    const flops = 2 * M * K * N;
    const kernel = KERNELS[variant];
    const r = bench(label, () => kernel(a, b, out, M, K, N), {
      warmup: 1,
      iters: flops > 1e9 ? 3 : 10,
    });
    const gflops = flops / (r.p50Ms / 1000) / 1e9;
    console.log(
      `${label.padEnd(30)}${variant.padEnd(11)}${`${M}×${K}×${N}`.padEnd(18)}${r.p50Ms.toFixed(1).padStart(9)}${gflops.toFixed(2).padStart(10)}`,
    );
  }
}

const MiB = 2 ** 20;
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)] as number;

/** Time full training steps of the spec model (T = 128) for each batch size and vocabulary. */
function benchModel(args: string[]) {
  const { values } = parseArgs({
    args,
    options: {
      batch: { type: 'string', default: '1,8,16' },
      vocab: { type: 'string', default: '2000,4000,8000' },
      iters: { type: 'string', default: '2' },
    },
  });
  const batches = values.batch.split(',').map(Number);
  const vocabs = values.vocab.split(',').map(Number);
  const iters = Number(values.iters);
  const T = DEFAULT_CONFIG.nCtx;
  console.log(
    `training steps of the spec model, T = ${T}, f32, single thread, median of ${iters} after 1 warm-up\n`,
  );
  console.log(
    ['vocab', 'B', 'forward', 'backward', 'optim', 'step', 'GFLOP/s', 'tok/s', 'RSS', 'estimate']
      .map((h, i) => (i < 2 ? h.padEnd(7) : h.padStart(10)))
      .join(''),
  );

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
        `${String(V).padEnd(7)}${String(B).padEnd(7)}${cells.map((c) => c.padStart(10)).join('')}`,
      );
    }
  }
}

const [command, ...rest] = process.argv.slice(2);
if (command === 'kernels') {
  benchKernels();
} else if (command === 'model') {
  benchModel(rest);
} else {
  console.error(
    'Usage: pnpm bench kernels | pnpm bench model [--batch 1,8,16] [--vocab 2000,4000,8000] [--iters 2]',
  );
  process.exitCode = 1;
}
