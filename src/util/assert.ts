import { fmtShape, type Shape } from './shape';

export class AssertionError extends Error {
  override name = 'AssertionError';
}

/**
 * Throw an AssertionError unless `condition` is truthy. Narrows types like `asserts`.
 * Pass a function as the message to avoid building strings in hot loops.
 */
export function assert(
  condition: unknown,
  message: string | (() => string) = 'Assertion failed',
): asserts condition {
  if (!condition) throw new AssertionError(typeof message === 'function' ? message() : message);
}

/**
 * Check a shape against an expected one. `null` in `expected` matches any size.
 *
 *     assertShape(x, [null, 128], 'x')   // "x: expected shape [*, 128], got [4, 64]"
 */
export function assertShape(
  actual: Shape | { readonly shape: Shape },
  expected: readonly (number | null)[],
  name = 'tensor',
): void {
  const shape = 'shape' in actual ? actual.shape : actual;
  const ok =
    shape.length === expected.length && expected.every((d, i) => d === null || d === shape[i]);
  if (!ok) {
    const want = `[${expected.map((d) => (d === null ? '*' : d)).join(', ')}]`;
    throw new AssertionError(`${name}: expected shape ${want}, got ${fmtShape(shape)}`);
  }
}

/** Throw if any value is NaN or ±Infinity, reporting the first offender and the total count. */
export function assertFinite(values: ArrayLike<number>, name = 'values'): void {
  let first = -1;
  let count = 0;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) {
      if (first < 0) first = i;
      count++;
    }
  }
  if (count > 0) {
    throw new AssertionError(
      `${name}: ${count} non-finite value(s) of ${values.length}; first is ${values[first]} at index ${first}`,
    );
  }
}
