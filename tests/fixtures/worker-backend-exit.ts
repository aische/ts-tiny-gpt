// Used by tests/node/matmul-workers.test.ts: uses the worker backend and never
// calls close(). The process must still exit on its own.
import { createWorkerBackend } from '../../src/node/matmul-workers';

const backend = await createWorkerBackend({ threads: 3, minWork: 0 });
const x = new Float32Array(16).fill(1);
const out = new Float32Array(16);
backend.matmul(x, x.slice(), out, 4, 4, 4);
console.log(out[0]);
