/** Number of base tokens: one per byte value. Token ids 0–255 are the raw bytes. */
export const BYTE_VOCAB_SIZE = 256;

/** Token ids must fit in a Uint16Array, which is how tokenized datasets are stored (issue 501). */
export const MAX_VOCAB_SIZE = 65536;

/** A learned merge: token ids `[left, right]` combine into a new token. */
export type Merge = readonly [number, number];

/**
 * A pair of token ids packed into one number, for use as a Map key.
 * Ids are < 65,536, so keys are < 2^32, and comparing keys compares (a, b)
 * lexicographically.
 */
export const pairKey = (a: number, b: number): number => a * MAX_VOCAB_SIZE + b;

/**
 * The bytes of every non-special token, indexed by id.
 *
 * Ids 0–255 are single bytes. Merge i creates id 256 + i, whose bytes are its
 * left token's bytes followed by its right token's bytes. A merge may only
 * refer to ids that already exist, i.e. bytes or earlier merges.
 */
export function buildVocabBytes(merges: readonly Merge[]): Uint8Array[] {
  const vocab: Uint8Array[] = [];
  for (let i = 0; i < BYTE_VOCAB_SIZE; i++) vocab.push(Uint8Array.of(i));
  merges.forEach(([a, b], i) => {
    const left = vocab[a];
    const right = vocab[b];
    if (!left || !right) {
      throw new Error(
        `Merge ${i} [${a}, ${b}] refers to a token that isn't defined yet (ids so far: 0–${vocab.length - 1})`,
      );
    }
    const bytes = new Uint8Array(left.length + right.length);
    bytes.set(left);
    bytes.set(right, left.length);
    vocab.push(bytes);
  });
  return vocab;
}
