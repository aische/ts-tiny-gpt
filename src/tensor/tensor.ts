/**
 * Tensor: an n-dimensional array of floats (.notes/decisions.md D-3).
 *
 * Storage is always contiguous and row-major: the last index varies fastest.
 * For shape [2, 3], element (i, j) lives at data[i * 3 + j]. There are no
 * strided views; operations that rearrange data (transpose, splitting heads)
 * copy it. That keeps every kernel a simple loop over a flat array.
 *
 * Two float types: f32 (the default, as in the spec) and f64. Gradient checks
 * need f64: finite differences in f32 carry ~1e-3 rounding noise, too much to
 * catch subtle backward bugs.
 *
 * This file holds only the container. Arithmetic lives in kernels (issue 202)
 * and differentiable ops (issues 204–205). Integer data such as token ids is
 * kept in plain Int32Arrays, not in Tensors.
 */
import type { Rng } from '../util/rng';
import { checkShape, fmtShape, numel, type Shape } from '../util/shape';

export type DType = 'f32' | 'f64';
export type Data = Float32Array | Float64Array;

/** A number, or arbitrarily nested arrays of numbers, e.g. [[1, 2], [3, 4]]. */
export type NestedArray = number | readonly NestedArray[];

/**
 * How a tensor was computed, recorded by autograd (src/autograd/graph.ts).
 * `backward` receives the gradient of the loss with respect to this tensor
 * and adds the gradients for `inputs` into their `.grad`.
 */
export interface GradFn {
  op: string;
  inputs: readonly Tensor[];
  backward: (grad: Tensor) => void;
  /** Set once backward() has released this node (inputs dropped). */
  freed?: true;
}

export interface TensorOptions {
  requiresGrad?: boolean;
  /** Optional label, e.g. a parameter name like "blocks.0.attn.w_qkv". */
  name?: string;
}

/** A new zero-filled typed array of the given float type. */
export function allocate(dtype: DType, length: number): Data {
  return dtype === 'f64' ? new Float64Array(length) : new Float32Array(length);
}

export class Tensor {
  readonly shape: Shape;
  readonly dtype: DType;
  readonly data: Data;
  /** Whether gradients should be computed for this tensor (used by autograd, issue 203). */
  requiresGrad: boolean;
  /** Accumulated gradient, same shape as this tensor; null until backward runs. */
  grad: Tensor | null = null;
  /** The op that produced this tensor, or null for a leaf (inputs, parameters, constants). */
  gradFn: GradFn | null = null;
  name: string | undefined;

  /** Wraps `data` without copying. Use the factory functions below to create tensors. */
  constructor(data: Data, shape: Shape, options: TensorOptions = {}) {
    checkShape(shape);
    if (data.length !== numel(shape)) {
      throw new RangeError(
        `Data length ${data.length} doesn't match shape ${fmtShape(shape)} (${numel(shape)} elements)`,
      );
    }
    this.data = data;
    this.shape = Object.freeze([...shape]);
    this.dtype = data instanceof Float64Array ? 'f64' : 'f32';
    this.requiresGrad = options.requiresGrad ?? false;
    this.name = options.name;
  }

  /** Number of elements. */
  get numel(): number {
    return this.data.length;
  }

  /** Number of dimensions (0 for a scalar). */
  get ndim(): number {
    return this.shape.length;
  }

  /** One element, e.g. `t.get(1, 2)`. Slow; for tests and debugging. */
  get(...index: number[]): number {
    return this.data[this.offset(index)] as number;
  }

  /** Set one element, e.g. `t.set([1, 2], 5)`. Slow; for tests and debugging. */
  set(index: readonly number[], value: number): void {
    this.data[this.offset(index)] = value;
  }

  /** Flat position of a multi-dimensional index in row-major order. */
  private offset(index: readonly number[]): number {
    if (index.length !== this.shape.length) {
      throw new RangeError(
        `Index [${index.join(', ')}] has ${index.length} dimensions; tensor has shape ${fmtShape(this.shape)}`,
      );
    }
    let offset = 0;
    for (let d = 0; d < index.length; d++) {
      const i = index[d] as number;
      const size = this.shape[d] as number;
      if (!Number.isInteger(i) || i < 0 || i >= size) {
        throw new RangeError(
          `Index [${index.join(', ')}] is out of range for shape ${fmtShape(this.shape)}`,
        );
      }
      offset = offset * size + i;
    }
    return offset;
  }

  /** The value of a single-element tensor (any shape with one element). */
  item(): number {
    if (this.numel !== 1) {
      throw new RangeError(`item() needs exactly one element; shape is ${fmtShape(this.shape)}`);
    }
    return this.data[0] as number;
  }

  /** The values as nested JS arrays (a plain number for a scalar). */
  toArray(): NestedArray {
    const build = (dim: number, offset: number): NestedArray => {
      if (dim === this.shape.length) return this.data[offset] as number;
      const size = this.shape[dim] as number;
      const stride = numel(this.shape.slice(dim + 1));
      return Array.from({ length: size }, (_, i) => build(dim + 1, offset + i * stride));
    };
    return build(0, 0);
  }

  /** A copy of the data and shape. Gradient state (`grad`, `requiresGrad`) is not copied. */
  clone(): Tensor {
    return new Tensor(this.data.slice(), this.shape);
  }

  /** A copy converted to another float type. */
  toDtype(dtype: DType): Tensor {
    const data = allocate(dtype, this.numel);
    data.set(this.data);
    return new Tensor(data, this.shape);
  }

  /** Readable summary: dtype, shape and values, eliding the middle of long dimensions. */
  toString(): string {
    const header = `Tensor ${this.dtype} ${fmtShape(this.shape)}${this.name ? ` "${this.name}"` : ''}`;
    return `${header}\n${formatValues(this)}`;
  }
}

/** Show at most this many items per dimension, as first/last halves around "...". */
const PREVIEW_ITEMS = 6;

function formatValues(t: Tensor): string {
  const fmtNum = (v: number) => (Number.isFinite(v) ? String(Number(v.toPrecision(4))) : String(v));
  const format = (dim: number, offset: number): string => {
    if (dim === t.shape.length) return fmtNum(t.data[offset] as number);
    const size = t.shape[dim] as number;
    const stride = numel(t.shape.slice(dim + 1));
    const keep =
      size <= PREVIEW_ITEMS
        ? Array.from({ length: size }, (_, i) => i)
        : [0, 1, 2, -1, size - 3, size - 2, size - 1];
    const items = keep.map((i) => (i < 0 ? '...' : format(dim + 1, offset + i * stride)));
    const separator = dim === t.shape.length - 1 ? ', ' : `,\n${' '.repeat(dim + 1)}`;
    return `[${items.join(separator)}]`;
  };
  return format(0, 0);
}

// ---------------------------------------------------------------------------
// Factory functions
// ---------------------------------------------------------------------------

export function zeros(shape: Shape, dtype: DType = 'f32', options?: TensorOptions): Tensor {
  return new Tensor(allocate(dtype, numel(shape)), shape, options);
}

export function full(
  shape: Shape,
  value: number,
  dtype: DType = 'f32',
  options?: TensorOptions,
): Tensor {
  const t = zeros(shape, dtype, options);
  t.data.fill(value);
  return t;
}

export function ones(shape: Shape, dtype: DType = 'f32', options?: TensorOptions): Tensor {
  return full(shape, 1, dtype, options);
}

/** A 0-dimensional tensor holding one value. */
export function scalar(value: number, dtype: DType = 'f32'): Tensor {
  return full([], value, dtype);
}

/** [0, 1, ..., n - 1] as a 1-D tensor. */
export function arange(n: number, dtype: DType = 'f32'): Tensor {
  const t = zeros([n], dtype);
  for (let i = 0; i < n; i++) t.data[i] = i;
  return t;
}

/**
 * A tensor from JS values (always copied).
 *
 *   fromArray([[1, 2, 3], [4, 5, 6]])        // shape [2, 3], inferred
 *   fromArray([1, 2, 3, 4, 5, 6], [2, 3])    // flat values plus an explicit shape
 *   fromArray(7)                             // scalar, shape []
 */
export function fromArray(
  values: NestedArray | ArrayLike<number>,
  shape?: Shape,
  dtype: DType = 'f32',
): Tensor {
  let flat: ArrayLike<number>;
  let inferred: number[];
  if (typeof values === 'number') {
    flat = [values];
    inferred = [];
  } else if (isNested(values)) {
    inferred = inferShape(values);
    flat = flatten(values);
  } else {
    flat = values as ArrayLike<number>;
    inferred = [flat.length];
  }

  const finalShape = shape ?? inferred;
  if (shape && numel(shape) !== flat.length) {
    throw new RangeError(
      `Got ${flat.length} values for shape ${fmtShape(shape)} (${numel(shape)} elements)`,
    );
  }
  if (shape && isNested(values) && inferred.length > 1) {
    throw new Error('Pass either nested arrays or flat values with a shape, not both');
  }
  const data = allocate(dtype, flat.length);
  data.set(flat);
  return new Tensor(data, finalShape);
}

/** All numbers of nested arrays, in row-major order. */
function flatten(values: readonly NestedArray[]): number[] {
  const out: number[] = [];
  const walk = (v: NestedArray) => {
    if (typeof v === 'number') out.push(v);
    else for (const child of v) walk(child);
  };
  walk(values);
  return out;
}

function isNested(values: unknown): values is readonly NestedArray[] {
  return Array.isArray(values);
}

/** Shape of nested arrays; throws if they're ragged or contain non-numbers. */
function inferShape(values: readonly NestedArray[]): number[] {
  const shape: number[] = [];
  let level: NestedArray = values;
  while (Array.isArray(level)) {
    shape.push(level.length);
    level = (level as readonly NestedArray[])[0] ?? 0;
  }
  const check = (v: NestedArray, dim: number, path: string) => {
    if (dim === shape.length) {
      if (typeof v !== 'number')
        throw new TypeError(`Expected a number at ${path}, got ${JSON.stringify(v)}`);
      return;
    }
    if (!Array.isArray(v) || v.length !== shape[dim]) {
      throw new RangeError(
        `Ragged array: expected ${shape[dim]} items at ${path || 'top level'}, got ${Array.isArray(v) ? v.length : JSON.stringify(v)}`,
      );
    }
    (v as readonly NestedArray[]).forEach((child, i) => {
      check(child, dim + 1, `${path}[${i}]`);
    });
  };
  check(values, 0, '');
  return shape;
}

export interface RandomOptions extends TensorOptions {
  dtype?: DType;
}

/** Normally distributed values with the given mean and standard deviation. */
export function randn(
  shape: Shape,
  rng: Rng,
  {
    mean = 0,
    std = 1,
    dtype = 'f32',
    ...options
  }: RandomOptions & { mean?: number; std?: number } = {},
): Tensor {
  const t = zeros(shape, dtype, options);
  for (let i = 0; i < t.numel; i++) t.data[i] = rng.normal(mean, std);
  return t;
}

/** Uniformly distributed values in [low, high). */
export function uniform(
  shape: Shape,
  rng: Rng,
  {
    low = 0,
    high = 1,
    dtype = 'f32',
    ...options
  }: RandomOptions & { low?: number; high?: number } = {},
): Tensor {
  const t = zeros(shape, dtype, options);
  for (let i = 0; i < t.numel; i++) t.data[i] = low + (high - low) * rng.uniform();
  return t;
}
