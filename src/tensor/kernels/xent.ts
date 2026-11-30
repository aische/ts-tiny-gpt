/**
 * Cross-entropy loss for next-token prediction.
 *
 * For a row of logits z and the correct token t:
 *   loss = −log softmax(z)[t] = logsumexp(z) − z[t]
 *   logsumexp(z) = m + log Σ_j exp(z_j − m),  m = max(z)
 *
 * Computing it this way never forms the probabilities explicitly, so it can't
 * take log(0) or overflow. The result is the mean over rows. Rows whose target
 * equals `ignoreIndex` (e.g. padding) are skipped and don't count toward the mean.
 */
import type { Data } from '../tensor';
import { checkLength } from './check';

export interface CrossEntropyOptions {
  /** If given, filled with softmax(z) per row (the backward pass needs it). */
  probs?: Data;
  /** Target value that marks rows to skip. */
  ignoreIndex?: number;
}

export interface CrossEntropyResult {
  /** Mean loss over counted rows (NaN if no row counted). */
  loss: number;
  /** Number of rows that counted. */
  count: number;
}

export function crossEntropy(
  logits: Data,
  targets: ArrayLike<number>,
  rows: number,
  vocab: number,
  options: CrossEntropyOptions = {},
): CrossEntropyResult {
  const { probs, ignoreIndex } = options;
  checkLength(logits, rows * vocab, 'logits', 'crossEntropy');
  checkLength(targets, rows, 'targets', 'crossEntropy');
  if (probs) checkLength(probs, rows * vocab, 'probs', 'crossEntropy');

  let total = 0;
  let count = 0;
  for (let r = 0; r < rows; r++) {
    const row = r * vocab;
    const t = targets[r] as number;
    const ignored = ignoreIndex !== undefined && t === ignoreIndex;
    if (!ignored && !(Number.isInteger(t) && t >= 0 && t < vocab)) {
      throw new RangeError(`crossEntropy: target ${t} in row ${r} is outside 0..${vocab - 1}`);
    }

    let max = Number.NEGATIVE_INFINITY;
    for (let j = 0; j < vocab; j++) max = Math.max(max, logits[row + j] as number);
    let sumExp = 0;
    for (let j = 0; j < vocab; j++) sumExp += Math.exp((logits[row + j] as number) - max);

    if (probs) {
      const inv = 1 / sumExp;
      for (let j = 0; j < vocab; j++)
        probs[row + j] = Math.exp((logits[row + j] as number) - max) * inv;
    }
    if (ignored) continue;
    total += max + Math.log(sumExp) - (logits[row + t] as number);
    count++;
  }
  return { loss: count > 0 ? total / count : Number.NaN, count };
}
