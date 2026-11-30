/**
 * LayerNorm module: learnable scale γ ("g") and shift β ("b") around the
 * fused `layerNorm` op. It normalizes each position's vector to mean 0 and
 * variance 1, then lets the model rescale it. That keeps the inputs to
 * attention and the MLP at a stable scale, however large the residual stream
 * grows.
 */
import { layerNorm } from '../autograd/fused';
import { Module } from '../nn/module';
import { LAYERNORM_EPS } from '../tensor/kernels/layernorm';
import { type DType, ones, type Tensor, zeros } from '../tensor/tensor';

export class LayerNorm extends Module {
  readonly g: Tensor;
  readonly b: Tensor;
  readonly eps: number;

  constructor(dim: number, options: { eps?: number; dtype?: DType } = {}) {
    super();
    const { eps = LAYERNORM_EPS, dtype = 'f32' } = options;
    this.eps = eps;
    this.g = this.registerParam('g', ones([dim], dtype));
    this.b = this.registerParam('b', zeros([dim], dtype));
  }

  forward(x: Tensor): Tensor {
    return layerNorm(x, this.g, this.b, this.eps);
  }
}
