/**
 * Building training examples and batches (spec §7.2, steps 6–7).
 *
 * A language model learns to predict each next token. From a window of T + 1
 * tokens x[0..T], the inputs are x[0..T−1] and the targets are x[1..T]:
 * position t sees tokens 0..t (causal attention) and must predict token t+1.
 * One window therefore yields T training examples at once.
 */
import { Rng, type RngState } from '../util/rng';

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

export interface Batch {
  /** Token ids, batchSize rows of seqLen, row-major. */
  inputs: Int32Array;
  /** The next token for every input position. */
  targets: Int32Array;
  /** Number of rows (the last evaluation batch can be smaller). */
  batchSize: number;
  seqLen: number;
}

export interface BatchSamplerState {
  rng: RngState;
  /** Batches drawn so far (informational). */
  drawn: number;
}

/**
 * Random training batches: each row is a window of seqLen + 1 tokens starting
 * at a uniformly random position, split into inputs and shifted targets.
 * Uses its own Rng (normally `rng.fork('data')`), whose state can be saved and
 * restored, so a resumed run continues with exactly the batches it would have
 * drawn (issue 504).
 */
export class BatchSampler {
  readonly batchSize: number;
  readonly seqLen: number;
  private rng: Rng;
  private drawn = 0;

  constructor(
    private readonly tokens: ArrayLike<number>,
    options: { batchSize: number; seqLen: number; rng: Rng },
  ) {
    const { batchSize, seqLen, rng } = options;
    if (
      !(Number.isInteger(batchSize) && batchSize >= 1 && Number.isInteger(seqLen) && seqLen >= 1)
    ) {
      throw new RangeError(`BatchSampler: batchSize and seqLen must be positive integers`);
    }
    if (tokens.length < seqLen + 1) {
      throw new RangeError(
        `BatchSampler: ${tokens.length} tokens can't fill a window of ${seqLen} + 1`,
      );
    }
    this.batchSize = batchSize;
    this.seqLen = seqLen;
    this.rng = rng;
  }

  /** Tokens predicted per batch. */
  get tokensPerBatch(): number {
    return this.batchSize * this.seqLen;
  }

  next(): Batch {
    const { batchSize: B, seqLen: T, tokens } = this;
    const inputs = new Int32Array(B * T);
    const targets = new Int32Array(B * T);
    // Valid starts are 0 .. N − T − 1, so the window's last target (start + T) exists.
    const starts = tokens.length - T;
    for (let b = 0; b < B; b++) {
      const start = this.rng.int(starts);
      for (let t = 0; t < T; t++) {
        inputs[b * T + t] = tokens[start + t] as number;
        targets[b * T + t] = tokens[start + t + 1] as number;
      }
    }
    this.drawn++;
    return { inputs, targets, batchSize: B, seqLen: T };
  }

  getState(): BatchSamplerState {
    return { rng: this.rng.getState(), drawn: this.drawn };
  }

  setState(state: BatchSamplerState): void {
    this.rng = Rng.fromState(state.rng);
    this.drawn = state.drawn;
  }
}

/**
 * Deterministic evaluation batches: consecutive, non-overlapping windows from
 * the start of `tokens`, so every evaluation sees the same text and each
 * position is predicted once. Windows start at 0, T, 2T, … while a full
 * window of T + 1 tokens fits; the last < T tokens are left out. The last
 * batch may have fewer than batchSize rows. `maxBatches` evaluates only the
 * first batches (a quick, but always identical, estimate).
 */
export function* evalBatches(
  tokens: ArrayLike<number>,
  batchSize: number,
  seqLen: number,
  maxBatches = Number.POSITIVE_INFINITY,
): Generator<Batch> {
  const T = seqLen;
  const windows = Math.floor((tokens.length - 1) / T);
  for (let first = 0, n = 0; first < windows && n < maxBatches; first += batchSize, n++) {
    const B = Math.min(batchSize, windows - first);
    const inputs = new Int32Array(B * T);
    const targets = new Int32Array(B * T);
    for (let b = 0; b < B; b++) {
      const start = (first + b) * T;
      for (let t = 0; t < T; t++) {
        inputs[b * T + t] = tokens[start + t] as number;
        targets[b * T + t] = tokens[start + t + 1] as number;
      }
    }
    yield { inputs, targets, batchSize: B, seqLen: T };
  }
}
