/** Main-thread side of a model worker: typed promises over postMessage. */
import type { TokenEvent, WorkerApi, WorkerMessage, WorkerRequest } from './service';

type Pending = {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
  onToken?: (token: TokenEvent) => void;
};

export class CancelledError extends Error {
  override name = 'CancelledError';
}

export class ModelClient {
  private worker!: Worker;
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;
  /** The checkpoint this worker has loaded (reloaded after `cancel`). */
  loadedPath: string | null = null;

  constructor() {
    this.start();
  }

  private start(): void {
    this.worker = new Worker(new URL('./model.worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
      const message = event.data;
      const p = this.pending.get(message.id);
      if (!p) return;
      if ('event' in message) {
        p.onToken?.(message.token);
        return;
      }
      this.pending.delete(message.id);
      if (message.ok) p.resolve(message.result);
      else p.reject(new Error(message.error));
    };
  }

  /** Requests sent but not answered yet (the worker handles one at a time). */
  get busy(): number {
    return this.pending.size;
  }

  call<M extends keyof WorkerApi>(
    method: M,
    args: Parameters<WorkerApi[M]>,
    onToken?: (token: TokenEvent) => void,
  ): Promise<ReturnType<WorkerApi[M]>> {
    const id = this.nextId++;
    const promise = new Promise<ReturnType<WorkerApi[M]>>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (value: unknown) => void,
        reject,
        ...(onToken ? { onToken } : {}),
      });
      this.worker.postMessage({ id, method, args } as WorkerRequest);
    });
    if (method === 'load') {
      const path = args[0] as string;
      promise.then(
        () => {
          this.loadedPath = path;
        },
        () => {},
      );
    }
    return promise;
  }

  /**
   * Stop whatever the worker is doing. A generation loop can't be interrupted
   * from outside, so the worker is replaced and the checkpoint reloaded
   * (~0.1 s). Pending calls reject with CancelledError.
   */
  async cancel(): Promise<void> {
    this.worker.terminate();
    for (const p of this.pending.values()) p.reject(new CancelledError('cancelled'));
    this.pending.clear();
    this.start();
    if (this.loadedPath) await this.call('load', [this.loadedPath]);
  }

  terminate(): void {
    this.worker.terminate();
  }
}
