/**
 * Stochastic gradient descent, optionally with momentum (PyTorch's form):
 *
 *   buf = μ·buf + g
 *   p  -= lr · buf          (without momentum: p -= lr · g)
 */
import { zeroGrad } from '../autograd/graph';
import { allocate, type Data, type Tensor } from '../tensor/tensor';
import { checkLr, type Optimizer, type ParamGroup, toGroups } from './optimizer';

export interface SGDOptions {
  lr: number;
  momentum?: number;
}

export class SGD implements Optimizer {
  lr: number;
  readonly momentum: number;
  private readonly params: Tensor[];
  private readonly buffers = new Map<Tensor, Data>();

  constructor(params: Tensor[] | ParamGroup[], options: SGDOptions) {
    checkLr(options.lr);
    this.lr = options.lr;
    this.momentum = options.momentum ?? 0;
    this.params = toGroups(params).flatMap((g) => g.params);
  }

  setLr(lr: number): void {
    checkLr(lr);
    this.lr = lr;
  }

  step(): void {
    for (const p of this.params) {
      const g = p.grad?.data;
      if (!g) continue;
      const w = p.data;
      if (this.momentum === 0) {
        for (let i = 0; i < w.length; i++) w[i] = (w[i] as number) - this.lr * (g[i] as number);
        continue;
      }
      let buf = this.buffers.get(p);
      if (!buf) {
        buf = allocate(p.dtype, p.numel);
        this.buffers.set(p, buf);
      }
      for (let i = 0; i < w.length; i++) {
        const b = this.momentum * (buf[i] as number) + (g[i] as number);
        buf[i] = b;
        w[i] = (w[i] as number) - this.lr * b;
      }
    }
  }

  zeroGrad(): void {
    zeroGrad(this.params);
  }
}
