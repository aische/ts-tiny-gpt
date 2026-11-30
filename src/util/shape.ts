/** A tensor shape: one size per dimension, outermost first. `[]` is a scalar. */
export type Shape = readonly number[];

/** Throw unless every dimension is a non-negative safe integer. */
export function checkShape(shape: Shape): void {
  for (let i = 0; i < shape.length; i++) {
    const d = shape[i];
    if (!Number.isSafeInteger(d) || (d as number) < 0) {
      throw new RangeError(`Invalid shape ${fmtShape(shape)}: dimension ${i} is ${d}`);
    }
  }
}

/** Number of elements in a tensor of this shape (1 for a scalar). */
export function numel(shape: Shape): number {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

export function shapeEq(a: Shape, b: Shape): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Format a shape for messages, e.g. `[4, 128]`. */
export function fmtShape(shape: Shape): string {
  return `[${shape.join(', ')}]`;
}
