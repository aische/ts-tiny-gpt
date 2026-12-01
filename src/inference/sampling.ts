/**
 * Turning next-token scores (logits) into a choice (spec §8).
 *
 *   1. temperature: divide the logits by T. T < 1 sharpens the distribution
 *      (more predictable text), T > 1 flattens it (more surprising text).
 *      T = 0 means greedy: always the most likely token.
 *   2. top-k: keep only the k highest-scoring tokens.
 *   3. softmax: turn the remaining scores into probabilities.
 *   4. top-p (nucleus): keep the smallest set of most likely tokens whose
 *      probabilities add up to at least p, dropping the long tail of
 *      unlikely tokens however many there are.
 *   5. renormalize and draw one token with the seeded Rng.
 *
 * Ties are broken by token id (lower first), so the result never depends on
 * sort stability. `distribution` exposes the final probabilities, for UIs
 * ("what else could have come next?") and for comparing interventions.
 */
import type { Rng } from '../util/rng';

export interface SamplingOptions {
  /** ≥ 0; 0 = greedy (argmax). Default 1 (the model's own distribution). */
  temperature?: number;
  /** Keep only the k most likely tokens (k ≥ 1). Default: all. */
  topK?: number;
  /** Keep the smallest set of most likely tokens with total probability ≥ p, in (0, 1]. Default 1. */
  topP?: number;
}

function check(logits: ArrayLike<number>, options: SamplingOptions): void {
  const { temperature = 1, topK, topP = 1 } = options;
  if (logits.length === 0) throw new RangeError('sampling: no logits');
  if (!(temperature >= 0) || !Number.isFinite(temperature)) {
    throw new RangeError(`sampling: temperature must be finite and >= 0, got ${temperature}`);
  }
  if (topK !== undefined && !(Number.isInteger(topK) && topK >= 1)) {
    throw new RangeError(`sampling: topK must be a positive integer, got ${topK}`);
  }
  if (!(topP > 0 && topP <= 1))
    throw new RangeError(`sampling: topP must be in (0, 1], got ${topP}`);
  let finite = 0;
  for (let i = 0; i < logits.length; i++) {
    const x = logits[i] as number;
    // -Infinity is allowed: it masks a token out (probability 0).
    if (Number.isNaN(x) || x === Number.POSITIVE_INFINITY) {
      throw new RangeError(`sampling: logit ${i} is ${x}`);
    }
    if (Number.isFinite(x)) finite++;
  }
  if (finite === 0) throw new RangeError('sampling: every logit is -Infinity');
}

/** Index of the largest value; the lowest index among equals. */
export function argmax(values: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if ((values[i] as number) > (values[best] as number)) best = i;
  }
  return best;
}

/** Token ids ordered by score, highest first; equal scores by id. */
function rankByScore(scores: ArrayLike<number>, ids: number[]): number[] {
  return ids.sort((a, b) => (scores[b] as number) - (scores[a] as number) || a - b);
}

/**
 * The probability of every token after temperature, top-k and top-p, as used
 * by `sample`. Filtered-out tokens have probability exactly 0.
 */
export function distribution(
  logits: ArrayLike<number>,
  options: SamplingOptions = {},
): Float64Array {
  check(logits, options);
  const { temperature = 1, topK, topP = 1 } = options;
  const V = logits.length;
  const probs = new Float64Array(V);
  if (temperature === 0) {
    probs[argmax(logits)] = 1;
    return probs;
  }

  // Candidates: all tokens, or the k highest-scoring ones.
  let candidates = Array.from({ length: V }, (_, i) => i);
  if (topK !== undefined && topK < V) candidates = rankByScore(logits, candidates).slice(0, topK);

  // Softmax over the candidates (temperature-scaled, max subtracted for stability).
  let max = Number.NEGATIVE_INFINITY;
  for (const i of candidates) max = Math.max(max, (logits[i] as number) / temperature);
  if (max === Number.NEGATIVE_INFINITY) {
    throw new RangeError('sampling: every token left after top-k has logit -Infinity');
  }
  let sum = 0;
  for (const i of candidates) {
    const e = Math.exp((logits[i] as number) / temperature - max);
    probs[i] = e;
    sum += e;
  }
  for (const i of candidates) probs[i] = (probs[i] as number) / sum;

  if (topP < 1) {
    const ranked = rankByScore(probs, candidates);
    let mass = 0;
    let keep = 0;
    while (keep < ranked.length && mass < topP) mass += probs[ranked[keep++] as number] as number;
    for (const i of ranked.slice(keep)) probs[i] = 0;
    for (const i of ranked.slice(0, keep)) probs[i] = (probs[i] as number) / mass;
  }
  return probs;
}

/**
 * Draw the next token. Greedy (temperature 0) takes the argmax and doesn't
 * use the Rng; otherwise exactly one number is drawn from it, so the same
 * seed and settings give the same tokens.
 */
export function sample(logits: ArrayLike<number>, options: SamplingOptions & { rng: Rng }): number {
  if (options.temperature === 0) {
    check(logits, options);
    return argmax(logits);
  }
  return options.rng.choiceWeighted(distribution(logits, options));
}
