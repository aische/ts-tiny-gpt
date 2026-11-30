/**
 * Byte Pair Encoding training (Sennrich et al., 2016, at the byte level as in GPT-2).
 *
 * Start with every pre-token (see pretokenize.ts) as a sequence of byte ids.
 * Then repeat:
 *   1. count every adjacent pair of ids, weighted by how often the word occurs;
 *   2. take the most frequent pair (a, b) and give it a new id;
 *   3. replace every occurrence of (a, b) with the new id.
 * The ordered list of merges *is* the tokenizer: encoding replays the same
 * merges in the same order (issue 103).
 *
 * Efficiency: recounting every pair after every merge would cost
 * O(merges × corpus). Instead the pair counts are kept up to date
 * incrementally. Only words containing the merged pair change, so only their
 * pairs are subtracted (old form) and added back (new form). An index from
 * each pair to the words containing it finds those words without a full scan.
 */
import { GPT2_PATTERN, pretokenize, splitOnSpecial, toBytes } from './pretokenize';
import { BYTE_VOCAB_SIZE, MAX_VOCAB_SIZE, type Merge, pairKey } from './vocab';

export interface CountOptions {
  /** Pre-tokenizer regex (default GPT-2's). */
  pattern?: string;
  /** Special tokens to cut out of the text; they never take part in merges. */
  specialTokens?: readonly string[];
}

export interface BpeTrainOptions extends CountOptions {
  /** Target vocabulary size: 256 byte tokens + merges + special tokens. At most 65,536. */
  vocabSize: number;
  /** Stop early when the best pair occurs fewer times than this. Default 2. */
  minFrequency?: number;
  /** Called after every merge. */
  onProgress?: (info: MergeProgress) => void;
  /**
   * After every merge, recount all pairs from scratch and compare them with the
   * incremental counts. Very slow; for tests only.
   */
  verifyCounts?: boolean;
}

export interface MergeProgress {
  /** 1-based number of this merge. */
  step: number;
  /** Merges planned (the actual number may be lower if training stops early). */
  total: number;
  pair: Merge;
  /** Id of the new token. */
  id: number;
  /** How many times the pair occurred in the corpus when it was merged. */
  count: number;
}

export interface BpeTrainResult {
  merges: Merge[];
  /** Special token → id. Specials get the ids right after the last merge. */
  specialTokens: Record<string, number>;
  pattern: string;
  /** Actual vocabulary size: 256 + merges + special tokens. Smaller than requested if training stopped early. */
  vocabSize: number;
  /** Number of tokens the training text encodes to with these merges (special tokens not counted). */
  tokenCount: number;
}

/** How often each pre-token occurs in the text, skipping special tokens. */
export function countPretokens(text: string, options: CountOptions = {}): Map<string, number> {
  const { pattern = GPT2_PATTERN, specialTokens = [] } = options;
  const counts = new Map<string, number>();
  for (const chunk of splitOnSpecial(text, specialTokens)) {
    if (chunk.special) continue;
    for (const p of pretokenize(chunk.text, pattern)) counts.set(p, (counts.get(p) ?? 0) + 1);
  }
  return counts;
}

/** Learn BPE merges from raw text. */
export function trainBpe(text: string, options: BpeTrainOptions): BpeTrainResult {
  return trainBpeFromCounts(countPretokens(text, options), options);
}

const unpack = (key: number): Merge => [Math.floor(key / MAX_VOCAB_SIZE), key % MAX_VOCAB_SIZE];

/** Learn BPE merges from pre-token counts (see `countPretokens`). */
export function trainBpeFromCounts(
  wordCounts: ReadonlyMap<string, number>,
  options: BpeTrainOptions,
): BpeTrainResult {
  const {
    vocabSize,
    pattern = GPT2_PATTERN,
    specialTokens = [],
    minFrequency = 2,
    onProgress,
    verifyCounts = false,
  } = options;
  validate(vocabSize, specialTokens, minFrequency);
  const plannedMerges = vocabSize - BYTE_VOCAB_SIZE - specialTokens.length;

  // Each distinct pre-token becomes a word: its current token ids and its frequency.
  const words: number[][] = [];
  const freqs: number[] = [];
  for (const [word, count] of wordCounts) {
    words.push(Array.from(toBytes(word)));
    freqs.push(count);
  }

  const pairCounts = new Map<number, number>();
  const wordsWithPair = new Map<number, Set<number>>(); // may contain stale entries; checked on use

  /** Add (sign = +1) or remove (sign = -1) all pairs of one word from the counts. */
  const updatePairs = (wordIndex: number, sign: 1 | -1) => {
    const w = words[wordIndex] as number[];
    const f = (freqs[wordIndex] as number) * sign;
    for (let i = 0; i + 1 < w.length; i++) {
      const key = pairKey(w[i] as number, w[i + 1] as number);
      const c = (pairCounts.get(key) ?? 0) + f;
      if (c === 0) pairCounts.delete(key);
      else pairCounts.set(key, c);
      if (sign > 0) {
        let set = wordsWithPair.get(key);
        if (!set) {
          set = new Set();
          wordsWithPair.set(key, set);
        }
        set.add(wordIndex);
      }
    }
  };
  for (let wi = 0; wi < words.length; wi++) updatePairs(wi, 1);

  const merges: Merge[] = [];
  while (merges.length < plannedMerges) {
    // Most frequent pair; ties go to the smallest (a, b) so training is deterministic.
    let bestKey = -1;
    let bestCount = 0;
    for (const [key, count] of pairCounts) {
      if (count > bestCount || (count === bestCount && key < bestKey)) {
        bestKey = key;
        bestCount = count;
      }
    }
    if (bestKey < 0 || bestCount < minFrequency) break;

    const [a, b] = unpack(bestKey);
    const id = BYTE_VOCAB_SIZE + merges.length;
    for (const wi of wordsWithPair.get(bestKey) ?? []) {
      const w = words[wi] as number[];
      if (!containsPair(w, a, b)) continue; // stale index entry
      updatePairs(wi, -1);
      words[wi] = mergePair(w, a, b, id);
      updatePairs(wi, 1);
    }
    wordsWithPair.delete(bestKey);
    merges.push([a, b]);

    onProgress?.({ step: merges.length, total: plannedMerges, pair: [a, b], id, count: bestCount });
    if (verifyCounts) checkCounts(words, freqs, pairCounts, merges.length);
  }

  const specials: Record<string, number> = {};
  specialTokens.forEach((s, i) => {
    specials[s] = BYTE_VOCAB_SIZE + merges.length + i;
  });
  let tokenCount = 0;
  words.forEach((w, wi) => {
    tokenCount += w.length * (freqs[wi] as number);
  });
  return {
    merges,
    specialTokens: specials,
    pattern,
    vocabSize: BYTE_VOCAB_SIZE + merges.length + specialTokens.length,
    tokenCount,
  };
}

/**
 * Replace each occurrence of the pair (a, b) with `id`, scanning left to right.
 * Occurrences don't overlap: with the merge (x, x), "x x x" becomes "xx x".
 */
export function mergePair(word: readonly number[], a: number, b: number, id: number): number[] {
  const out: number[] = [];
  let i = 0;
  while (i < word.length) {
    if (i + 1 < word.length && word[i] === a && word[i + 1] === b) {
      out.push(id);
      i += 2;
    } else {
      out.push(word[i] as number);
      i += 1;
    }
  }
  return out;
}

function containsPair(word: readonly number[], a: number, b: number): boolean {
  for (let i = 0; i + 1 < word.length; i++) if (word[i] === a && word[i + 1] === b) return true;
  return false;
}

function validate(vocabSize: number, specialTokens: readonly string[], minFrequency: number) {
  const minSize = BYTE_VOCAB_SIZE + specialTokens.length;
  if (!Number.isInteger(vocabSize) || vocabSize < minSize || vocabSize > MAX_VOCAB_SIZE) {
    throw new RangeError(
      `vocabSize must be an integer from ${minSize} (256 bytes + ${specialTokens.length} special tokens) to ${MAX_VOCAB_SIZE}, got ${vocabSize}`,
    );
  }
  if (new Set(specialTokens).size !== specialTokens.length) {
    throw new Error('specialTokens contains duplicates');
  }
  if (specialTokens.some((s) => s.length === 0)) {
    throw new Error('specialTokens must not contain an empty string');
  }
  if (!(minFrequency >= 1)) throw new RangeError(`minFrequency must be >= 1, got ${minFrequency}`);
}

/** Recount all pairs from scratch and compare with the incremental counts (verifyCounts). */
function checkCounts(
  words: readonly number[][],
  freqs: readonly number[],
  pairCounts: ReadonlyMap<number, number>,
  step: number,
) {
  const fresh = new Map<number, number>();
  words.forEach((w, wi) => {
    for (let i = 0; i + 1 < w.length; i++) {
      const key = pairKey(w[i] as number, w[i + 1] as number);
      fresh.set(key, (fresh.get(key) ?? 0) + (freqs[wi] as number));
    }
  });
  const mismatch = (detail: string) =>
    new Error(`Incremental pair counts are wrong after merge ${step}: ${detail}`);
  if (fresh.size !== pairCounts.size) {
    throw mismatch(`${pairCounts.size} pairs tracked, ${fresh.size} actually present`);
  }
  for (const [key, count] of fresh) {
    if (pairCounts.get(key) !== count) {
      throw mismatch(`pair ${unpack(key)} has ${pairCounts.get(key)}, should be ${count}`);
    }
  }
}
