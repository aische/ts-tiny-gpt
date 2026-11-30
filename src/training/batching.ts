/**
 * Building training examples (issue 502 extends this file).
 *
 * A language model learns to predict each next token. From a window of T + 1
 * tokens x[0..T], the inputs are x[0..T−1] and the targets are x[1..T]:
 * position t sees tokens 0..t (causal attention) and must predict token t+1.
 * One window therefore yields T training examples at once.
 */

export interface InputTargets {
  inputs: Int32Array;
  targets: Int32Array;
}

/** Inputs tokens[start .. start+T) and targets tokens[start+1 .. start+T+1). */
export function makeInputTargets(
  tokens: ArrayLike<number>,
  start: number,
  T: number,
): InputTargets {
  if (
    !(
      Number.isInteger(start) &&
      Number.isInteger(T) &&
      start >= 0 &&
      T >= 1 &&
      start + T < tokens.length
    )
  ) {
    throw new RangeError(
      `makeInputTargets: a window of ${T} + 1 tokens at ${start} doesn't fit in ${tokens.length} tokens`,
    );
  }
  const inputs = new Int32Array(T);
  const targets = new Int32Array(T);
  for (let t = 0; t < T; t++) {
    inputs[t] = tokens[start + t] as number;
    targets[t] = tokens[start + t + 1] as number;
  }
  return { inputs, targets };
}
