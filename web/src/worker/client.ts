/** Main-thread side of the model worker: typed promises over postMessage. */
import type { WorkerApi, WorkerMessage, WorkerRequest } from './service';

type Pending = {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
  onToken?: (delta: string) => void;
};

export class ModelClient {
  private readonly worker = new Worker(new URL('./model.worker.ts', import.meta.url), {
    type: 'module',
  });
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;
  /** Requests sent but not answered yet (the worker handles one at a time). */
  busy = 0;

  constructor() {
    this.worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
      const message = event.data;
      const p = this.pending.get(message.id);
      if (!p) return;
      if ('event' in message) {
        p.onToken?.(message.delta);
        return;
      }
      this.pending.delete(message.id);
      this.busy--;
      if (message.ok) p.resolve(message.result);
      else p.reject(new Error(message.error));
    };
  }

  call<M extends keyof WorkerApi>(
    method: M,
    args: Parameters<WorkerApi[M]>,
    onToken?: (delta: string) => void,
  ): Promise<ReturnType<WorkerApi[M]>> {
    const id = this.nextId++;
    this.busy++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (value: unknown) => void,
        reject,
        ...(onToken ? { onToken } : {}),
      });
      this.worker.postMessage({ id, method, args } as WorkerRequest);
    });
  }

  terminate(): void {
    this.worker.terminate();
  }
}
