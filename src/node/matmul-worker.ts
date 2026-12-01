/**
 * Worker thread of the matmul backend (src/node/matmul-workers.ts). Sleeps
 * until the job generation changes, computes chunks of the job, reports done.
 */
import { parentPort, workerData } from 'node:worker_threads';
import { Op, runChunks, type SharedBuffers, Slot } from './matmul-job.ts';

const buffers = workerData as SharedBuffers;
const control = new Int32Array(buffers.control);
let generation = 0; // jobs start at generation 1

parentPort?.postMessage('ready');
for (;;) {
  Atomics.wait(control, Slot.generation, generation);
  generation = Atomics.load(control, Slot.generation);
  if (Atomics.load(control, Slot.op) === Op.stop) break;
  try {
    runChunks(control, buffers);
  } catch (e) {
    Atomics.store(control, Slot.error, 1);
    parentPort?.postMessage(`error: ${(e as Error).stack ?? e}`);
  }
  Atomics.add(control, Slot.done, 1);
  Atomics.notify(control, Slot.done);
}
