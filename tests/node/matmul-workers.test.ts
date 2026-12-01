import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { TEST_TINY_CONFIG } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { createWorkerBackend, type WorkerBackend } from '../../src/node/matmul-workers';
import { type Backend, cpuBackend, setBackend } from '../../src/tensor/backend';
import type { DType } from '../../src/tensor/tensor';
import type { TrainStepRecord } from '../../src/training/metrics';
import { DEFAULT_TRAIN_CONFIG, Trainer } from '../../src/training/trainer';
import { Rng } from '../../src/util/rng';

let workers: WorkerBackend;
beforeAll(async () => {
  // minWork 0: every matmul goes through the workers, however small.
  workers = await createWorkerBackend({ threads: 4, minWork: 0 });
});
afterAll(async () => {
  setBackend(cpuBackend);
  await workers.close();
});

const rng = new Rng('workers');
const random = (n: number, dtype: DType) => {
  const values = Array.from({ length: n }, () => rng.normal());
  return dtype === 'f32' ? Float32Array.from(values) : Float64Array.from(values);
};

type Single = 'matmul' | 'matmulABt' | 'matmulAtB';
const sizes = (op: Single, M: number, K: number, N: number) =>
  op === 'matmul'
    ? [M * K, K * N, M * N]
    : op === 'matmulABt'
      ? [M * K, N * K, M * N]
      : [M * K, M * N, K * N];

describe('worker matmul backend', () => {
  it('equals the CPU kernels bit for bit: every variant, f32 and f64, with and without accumulate', () => {
    // Includes 1-row and 1-column cases, primes (chunks that don't divide evenly),
    // more rows than threads × chunks, and fewer.
    const shapes: [number, number, number][] = [
      [1, 1, 1],
      [1, 7, 3],
      [5, 1, 9],
      [13, 17, 11],
      [64, 32, 48],
      [97, 61, 3],
      [300, 16, 40],
    ];
    let checked = 0;
    for (const dtype of ['f32', 'f64'] as const) {
      for (const op of ['matmul', 'matmulABt', 'matmulAtB'] as const) {
        for (const [M, K, N] of shapes) {
          for (const accumulate of [false, true]) {
            const [aLen, bLen, outLen] = sizes(op, M, K, N) as [number, number, number];
            const a = random(aLen, dtype);
            const b = random(bLen, dtype);
            const init = random(outLen, dtype);
            const expected = init.slice();
            const actual = init.slice();
            cpuBackend[op](a, b, expected, M, K, N, accumulate);
            workers[op](a, b, actual, M, K, N, accumulate);
            expect(actual).toEqual(expected);
            checked++;
          }
        }
      }
    }
    expect(checked).toBe(2 * 3 * 7 * 2);
  });

  it('equals the CPU kernels for batched products, including chunks that span matrices', () => {
    for (const dtype of ['f32', 'f64'] as const) {
      for (const [name, op] of [
        ['batchedMatmul', 'matmul'],
        ['batchedMatmulABt', 'matmulABt'],
        ['batchedMatmulAtB', 'matmulAtB'],
      ] as const) {
        for (const [batch, M, K, N] of [
          [1, 9, 4, 5],
          [7, 5, 3, 6],
          [24, 16, 8, 16],
        ] as const) {
          for (const accumulate of [false, true]) {
            const [aLen, bLen, outLen] = sizes(op, M, K, N) as [number, number, number];
            const a = random(batch * aLen, dtype);
            const b = random(batch * bLen, dtype);
            const init = random(batch * outLen, dtype);
            const expected = init.slice();
            const actual = init.slice();
            cpuBackend[name](a, b, expected, batch, M, K, N, accumulate);
            workers[name](a, b, actual, batch, M, K, N, accumulate);
            expect(actual).toEqual(expected);
          }
        }
      }
    }
  });

  it('grows its shared buffers for larger operands and checks sizes like the CPU kernels', () => {
    const small = random(4, 'f32');
    const out = new Float32Array(4);
    workers.matmul(small, small, out, 2, 2, 2);
    const [M, K, N] = [200, 300, 100];
    const a = random(M * K, 'f32');
    const b = random(K * N, 'f32');
    const expected = new Float32Array(M * N);
    const actual = new Float32Array(M * N);
    cpuBackend.matmul(a, b, expected, M, K, N);
    workers.matmul(a, b, actual, M, K, N);
    expect(actual).toEqual(expected);
    expect(() => workers.matmul(a, b, actual, M, K + 1, N)).toThrow(/A has length/);
    expect(() => workers.matmul(a, b, a, M, K, N)).toThrow();
  });

  it('trains identically to the CPU backend: same losses and weights for 20 steps', async () => {
    const run = async (backend: Backend) => {
      setBackend(backend);
      try {
        const records: TrainStepRecord[] = [];
        const trainer = new Trainer(
          new GPT(TEST_TINY_CONFIG, { seed: 'workers' }),
          {
            train: Uint16Array.from({ length: 3000 }, (_, i) => (i * 7 + (i >> 3)) % 64),
            val: Uint16Array.from({ length: 400 }, (_, i) => (i * 5) % 64),
          },
          {
            ...DEFAULT_TRAIN_CONFIG,
            steps: 20,
            batchSize: 8,
            seqLen: 16,
            gradAccumSteps: 2,
            warmupSteps: 2,
            lr: 1e-2,
            evalEvery: 10,
            evalBatches: 2,
            ckptEvery: 0,
            layerStatsEvery: 5,
            seed: 'workers',
          },
          { onStep: (r) => records.push(r) },
        );
        await trainer.run();
        return { records, trainer };
      } finally {
        setBackend(cpuBackend);
      }
    };
    const cpu = await run(cpuBackend);
    const par = await run(workers);
    const numbers = (r: TrainStepRecord) => [
      r.trainLoss,
      r.gradNorm,
      r.paramNorm,
      r.updateRatio,
      r.layerGradNorms,
    ];
    expect(par.records.map(numbers)).toEqual(cpu.records.map(numbers));
    expect(par.trainer.lastEval?.valLoss).toBe(cpu.trainer.lastEval?.valLoss);
    const params = cpu.trainer.model.parameters();
    par.trainer.model.parameters().forEach((p, i) => {
      expect(p.data).toEqual(params[i]?.data);
    });
  });

  it('lets the process exit without close() (idle workers keep nothing alive)', () => {
    const root = join(import.meta.dirname, '../..');
    const output = execFileSync(
      join(root, 'node_modules/.bin/tsx'),
      [join(root, 'tests/fixtures/worker-backend-exit.ts')],
      { encoding: 'utf8', timeout: 20_000 },
    );
    expect(output.trim()).toBe('4');
  });

  it('refuses to run after close()', async () => {
    const backend = await createWorkerBackend({ threads: 2, minWork: 0 });
    await backend.close();
    const x = new Float32Array(4);
    expect(() => backend.matmul(x, x.slice(), new Float32Array(4), 2, 2, 2)).toThrow(/after close/);
  });
});
