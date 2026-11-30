import type { Data } from '../tensor';

/** Throw unless an array has exactly the expected length (catches wrong dimensions early). */
export function checkLength(arr: ArrayLike<number>, expected: number, name: string, fn: string) {
  if (arr.length !== expected) {
    throw new RangeError(`${fn}: ${name} has length ${arr.length}, expected ${expected}`);
  }
}

/**
 * Throw if `out` shares memory with an input. Kernels that read inputs while
 * writing outputs (like matmul) would silently compute garbage.
 */
export function checkNoOverlap(out: Data, input: Data, name: string, fn: string) {
  if (out.buffer !== input.buffer) return;
  const outStart = out.byteOffset;
  const outEnd = outStart + out.byteLength;
  const inStart = input.byteOffset;
  const inEnd = inStart + input.byteLength;
  if (outStart < inEnd && inStart < outEnd) {
    throw new Error(`${fn}: the output overlaps ${name}; use a separate output array`);
  }
}
