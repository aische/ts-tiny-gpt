/**
 * Seeded pseudo-random number generator.
 *
 * Every source of randomness in the project (weight init, batch sampling,
 * token sampling) goes through this class. That makes runs reproducible from a
 * seed, and lets training resume exactly from a saved state
 * (.notes/decisions.md D-9). Never use Math.random in src/.
 *
 * Generator: sfc32 ("Small Fast Counting", Chris Doty-Humphrey, from the
 * PractRand suite). 128-bit state, 32-bit output, passes PractRand and BigCrush.
 *
 * Seeding: the seed is turned into a string key, hashed to 32 bits with
 * FNV-1a, then expanded into the four state words with splitmix32. That way,
 * similar seeds (1, 2, 3) still give unrelated streams.
 */

/** A seed is any safe integer or string. Numbers and their string form are equivalent. */
export type Seed = number | string;

/** Plain, JSON-serializable snapshot of a generator. */
export interface RngState {
  /** Seed key the generator was created from. `fork()` derives child keys from it. */
  key: string;
  /** The four 32-bit sfc32 state words (unsigned). */
  s: [number, number, number, number];
  /** Second Box–Muller value waiting to be returned by `normal()`, if any. */
  spare: number | null;
}

const TWO_POW_32 = 4294967296;

/** FNV-1a hash of a string's UTF-16 code units, as an unsigned 32-bit integer. */
function fnv1a32(str: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** splitmix32: a simple generator used only to expand one 32-bit seed into the sfc32 state. */
function splitmix32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x9e3779b9) | 0;
    let t = a ^ (a >>> 16);
    t = Math.imul(t, 0x21f0aaad);
    t ^= t >>> 15;
    t = Math.imul(t, 0x735a2d97);
    t ^= t >>> 15;
    return t >>> 0;
  };
}

export class Rng {
  /** Seed key this generator was created from. */
  readonly key: string;
  private a: number;
  private b: number;
  private c: number;
  private d: number;
  private spare: number | null = null;

  constructor(seed: Seed) {
    if (typeof seed === 'number' && !Number.isSafeInteger(seed)) {
      throw new RangeError(`Rng seed must be a safe integer or a string, got ${seed}`);
    }
    this.key = String(seed);
    const next = splitmix32(fnv1a32(this.key));
    this.a = next();
    this.b = next();
    this.c = next();
    this.d = next();
    // Discard the first outputs, as is customary for sfc32, so the state is well mixed.
    for (let i = 0; i < 15; i++) this.nextU32();
  }

  /** Restore a generator from `getState()`. It continues the exact same sequence. */
  static fromState(state: RngState): Rng {
    const { key, s, spare } = state;
    if (typeof key !== 'string') throw new TypeError('RngState.key must be a string');
    if (!Array.isArray(s) || s.length !== 4 || !s.every((w) => Number.isInteger(w))) {
      throw new TypeError('RngState.s must be four 32-bit integers');
    }
    if (spare !== null && typeof spare !== 'number') {
      throw new TypeError('RngState.spare must be a number or null');
    }
    const rng = new Rng(key);
    [rng.a, rng.b, rng.c, rng.d] = s;
    rng.spare = spare;
    return rng;
  }

  /** Snapshot of the full generator state (JSON-serializable). */
  getState(): RngState {
    return {
      key: this.key,
      s: [this.a >>> 0, this.b >>> 0, this.c >>> 0, this.d >>> 0],
      spare: this.spare,
    };
  }

  /**
   * An independent generator for a named purpose, e.g. `rng.fork('init')`.
   * The child depends only on this generator's seed key and the name, not on how
   * many numbers have been drawn, so `fork('data')` is always the same stream.
   */
  fork(name: string): Rng {
    return new Rng(`${this.key}/${name}`);
  }

  /** Next raw output: an unsigned 32-bit integer (one sfc32 step). */
  nextU32(): number {
    let { a, b, c, d } = this;
    let t = (a + b) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    d = (d + 1) | 0;
    t = (t + d) | 0;
    c = (c + t) | 0;
    this.a = a;
    this.b = b;
    this.c = c;
    this.d = d;
    return t >>> 0;
  }

  /** Uniform float in [0, 1), with 32 bits of resolution. */
  uniform(): number {
    return this.nextU32() / TWO_POW_32;
  }

  /**
   * Uniform integer in [0, n), without modulo bias.
   * Plain `nextU32() % n` would favour small results whenever n doesn't divide 2³²,
   * so draws from the incomplete last block are rejected and redrawn.
   */
  int(n: number): number {
    if (!Number.isInteger(n) || n < 1 || n > TWO_POW_32) {
      throw new RangeError(`int(n) needs an integer 1 <= n <= 2^32, got ${n}`);
    }
    const limit = TWO_POW_32 - (TWO_POW_32 % n);
    let x = this.nextU32();
    while (x >= limit) x = this.nextU32();
    return x % n;
  }

  /**
   * Normally distributed float (Box–Muller transform).
   * Each transform yields two independent values; the second is kept in the
   * state as `spare`, so `getState()` captures it and a restored generator
   * continues exactly.
   */
  normal(mean = 0, std = 1): number {
    if (this.spare !== null) {
      const z = this.spare;
      this.spare = null;
      return mean + std * z;
    }
    const u1 = 1 - this.uniform(); // in (0, 1], so log(u1) is finite
    const u2 = this.uniform();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    this.spare = r * Math.sin(theta);
    return mean + std * r * Math.cos(theta);
  }

  /** Shuffle an array in place (Fisher–Yates) and return it. */
  shuffle<T>(arr: T[]): T[] {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = this.int(i + 1);
      const tmp = arr[i] as T;
      arr[i] = arr[j] as T;
      arr[j] = tmp;
    }
    return arr;
  }

  /**
   * Index drawn with probability proportional to its weight.
   * Weights must be finite and non-negative; they don't need to sum to 1.
   */
  choiceWeighted(weights: ArrayLike<number>): number {
    let total = 0;
    for (let i = 0; i < weights.length; i++) {
      const w = weights[i] ?? Number.NaN;
      if (!(w >= 0) || !Number.isFinite(w)) {
        throw new RangeError(
          `choiceWeighted: weight ${i} is ${w}; weights must be finite and >= 0`,
        );
      }
      total += w;
    }
    if (!(total > 0)) throw new RangeError('choiceWeighted: weights must have a positive sum');

    let u = this.uniform() * total;
    let lastPositive = -1;
    for (let i = 0; i < weights.length; i++) {
      const w = weights[i] ?? 0;
      if (w > 0) {
        lastPositive = i;
        if (u < w) return i;
        u -= w;
      }
    }
    // Only reached through floating-point rounding when u lands at the very end.
    return lastPositive;
  }
}
