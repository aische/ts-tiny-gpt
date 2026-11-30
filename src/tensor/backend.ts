/**
 * The swappable part of the numerical engine (.notes/decisions.md D-4).
 *
 * Matrix multiplication dominates the cost of training. Differentiable ops
 * call matmuls through the current backend, so a faster implementation (worker
 * threads in issue 506; WASM or WebGPU in 902) can replace the plain CPU
 * kernels without touching model code. Every backend must give the same
 * results as `cpuBackend` (up to floating-point rounding where documented).
 */
import { matmul, matmulABt, matmulAtB } from './kernels/matmul';

export interface Backend {
  name: string;
  matmul: typeof matmul;
  matmulABt: typeof matmulABt;
  matmulAtB: typeof matmulAtB;
}

export const cpuBackend: Backend = { name: 'cpu', matmul, matmulABt, matmulAtB };

let current: Backend = cpuBackend;

export function getBackend(): Backend {
  return current;
}

export function setBackend(backend: Backend): void {
  current = backend;
}
