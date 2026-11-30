/**
 * Benchmarks.
 *
 *   pnpm bench kernels    matmul throughput (GFLOP/s) on the shapes of one training step
 *
 * Issue 405 adds whole-model benchmarks.
 */
import { matmul, matmulABt, matmulAtB } from '../src/tensor/kernels/matmul';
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

const command = process.argv[2];
if (command === 'kernels') {
  benchKernels();
} else {
  console.error('Usage: pnpm bench kernels');
  process.exitCode = 1;
}
