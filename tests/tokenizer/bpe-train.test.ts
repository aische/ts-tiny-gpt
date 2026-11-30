import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  countPretokens,
  type MergeProgress,
  mergePair,
  trainBpe,
  trainBpeFromCounts,
} from '../../src/tokenizer/bpe-train';
import { fromBytes } from '../../src/tokenizer/pretokenize';
import { buildVocabBytes } from '../../src/tokenizer/vocab';

const SHAKESPEARE = join(import.meta.dirname, '..', '..', 'data', 'raw', 'tinyshakespeare.txt');
const haveShakespeare = existsSync(SHAKESPEARE);

const EOT = '<|endoftext|>';

/** A small corpus with repeated words, enough for a few hundred merges. */
const CORPUS = `
The king and the queen walked to the castle. The queen said to the king:
"The castle is cold, and the night is long." The king laughed, and the knights
laughed with the king. Then the queen's knights rode out, and the king's men
followed the queen through the long, cold night. Nobody slept in the castle.
${EOT}
It's 2024, and they're testing tokenizers: tokenization, tokenized, tokenizing.
Ünïcödé wörds, 日本語, and emoji 👋👋👋 appear too.
`.repeat(3);

const tokenStrings = (merges: Parameters<typeof buildVocabBytes>[0]) =>
  buildVocabBytes(merges).map(fromBytes);

describe('mergePair', () => {
  it('replaces every occurrence of the pair, left to right', () => {
    expect(mergePair([1, 2, 3, 1, 2], 1, 2, 9)).toEqual([9, 3, 9]);
    expect(mergePair([1, 3], 1, 2, 9)).toEqual([1, 3]);
    expect(mergePair([], 1, 2, 9)).toEqual([]);
  });

  it('does not overlap occurrences: (x, x) turns x x x into xx x', () => {
    expect(mergePair([5, 5, 5], 5, 5, 9)).toEqual([9, 5]);
    expect(mergePair([5, 5, 5, 5], 5, 5, 9)).toEqual([9, 9]);
  });
});

describe('trainBpe', () => {
  it('reproduces the Wikipedia example: aaabdaaabac', () => {
    // Worked by hand: aa occurs 4 times → Z. Then (Z, a) and (a, b) both occur
    // twice; the tie goes to the smaller pair (97, 98), so ab → Y.
    // Then (Z, Y) occurs twice → X. Every other pair occurs once (< minFrequency 2).
    const { merges, vocabSize, tokenCount } = trainBpe('aaabdaaabac', { vocabSize: 1000 });
    expect(merges).toEqual([
      [97, 97], // 256 = "aa"
      [97, 98], // 257 = "ab"
      [256, 257], // 258 = "aaab"
    ]);
    expect(vocabSize).toBe(259);
    expect(tokenCount).toBe(5); // [aaab, d, aaab, a, c]
    expect(tokenStrings(merges).slice(256)).toEqual(['aa', 'ab', 'aaab']);
  });

  it('continues past single occurrences when minFrequency is 1', () => {
    const { merges } = trainBpe('aaabdaaabac', { vocabSize: 1000, minFrequency: 1 });
    // The word ends up as a single token, so merging stops when no pairs are left.
    expect(tokenStrings(merges).at(-1)).toBe('aaabdaaabac');
  });

  it('stops at the requested vocabulary size', () => {
    const result = trainBpe(CORPUS, { vocabSize: 300 });
    expect(result.merges).toHaveLength(44);
    expect(result.vocabSize).toBe(300);
  });

  it('is deterministic', () => {
    const a = trainBpe(CORPUS, { vocabSize: 400 });
    const b = trainBpe(CORPUS, { vocabSize: 400 });
    expect(a).toEqual(b);
  });

  it('gives a smaller vocabulary the first merges of a larger one', () => {
    const small = trainBpe(CORPUS, { vocabSize: 350 }).merges;
    const large = trainBpe(CORPUS, { vocabSize: 500 }).merges;
    expect(large.slice(0, small.length)).toEqual(small);
  });

  it('does not depend on the order in which words are first seen', () => {
    const counts = countPretokens(CORPUS);
    const reversed = new Map([...counts].reverse());
    expect(trainBpeFromCounts(reversed, { vocabSize: 400 }).merges).toEqual(
      trainBpeFromCounts(counts, { vocabSize: 400 }).merges,
    );
  });

  it('keeps incremental pair counts equal to a full recount after every merge', () => {
    // Runs until no pairs are left: every word in CORPUS has become a single token.
    const { merges } = trainBpe(CORPUS, { vocabSize: 600, minFrequency: 1, verifyCounts: true });
    expect(merges).toHaveLength(162);
  });

  it('only merges within pre-tokens, so no token spans a word boundary', () => {
    const { merges } = trainBpe(CORPUS, { vocabSize: 600, minFrequency: 1 });
    for (const token of tokenStrings(merges).slice(256)) {
      // A pre-token has at most one leading space and never mixes letters with spaces inside.
      expect(token).not.toMatch(/\S\s/);
      expect(token).not.toMatch(/\p{L}\p{N}|\p{N}\p{L}/u);
    }
  });

  it('learns frequent whole words with their leading space', () => {
    const tokens = tokenStrings(trainBpe(CORPUS, { vocabSize: 400 }).merges);
    for (const word of [' the', ' king', ' queen', ' castle']) expect(tokens).toContain(word);
  });

  it('assigns special tokens the ids after the merges and never merges their text', () => {
    const result = trainBpe(`${EOT}${EOT} hello hello ${EOT}`, {
      vocabSize: 300,
      specialTokens: [EOT],
    });
    expect(result.specialTokens).toEqual({ [EOT]: result.vocabSize - 1 });
    const tokens = tokenStrings(result.merges);
    expect(tokens.some((t) => t.includes('<|') || t.includes('|>'))).toBe(false);
    expect(tokens).toContain(' hello');
  });

  it('reports progress for every merge', () => {
    const seen: MergeProgress[] = [];
    const { merges } = trainBpe('aaabdaaabac', {
      vocabSize: 1000,
      onProgress: (p) => seen.push(p),
    });
    expect(seen.map((p) => p.step)).toEqual([1, 2, 3]);
    expect(seen.map((p) => p.count)).toEqual([4, 2, 2]);
    expect(seen.map((p) => p.id)).toEqual([256, 257, 258]);
    expect(seen.map((p) => p.pair)).toEqual(merges);
    expect(seen[0]?.total).toBe(1000 - 256);
  });

  it('handles empty text', () => {
    expect(trainBpe('', { vocabSize: 300 })).toEqual({
      merges: [],
      specialTokens: {},
      pattern: expect.any(String),
      vocabSize: 256,
      tokenCount: 0,
    });
  });

  it('rejects invalid options', () => {
    expect(() => trainBpe('x', { vocabSize: 255 })).toThrow(RangeError);
    expect(() => trainBpe('x', { vocabSize: 256, specialTokens: [EOT] })).toThrow(RangeError);
    expect(() => trainBpe('x', { vocabSize: 65537 })).toThrow(RangeError);
    expect(() => trainBpe('x', { vocabSize: 300.5 })).toThrow(RangeError);
    expect(() => trainBpe('x', { vocabSize: 300, specialTokens: [EOT, EOT] })).toThrow(
      /duplicates/,
    );
    expect(() => trainBpe('x', { vocabSize: 300, specialTokens: [''] })).toThrow(/empty/);
    expect(() => trainBpe('x', { vocabSize: 300, minFrequency: 0 })).toThrow(RangeError);
  });
});

describe('buildVocabBytes', () => {
  it('starts with the 256 single bytes and concatenates merged tokens', () => {
    const vocab = buildVocabBytes([
      [104, 105], // "hi"
      [256, 33], // "hi!"
    ]);
    expect(vocab).toHaveLength(258);
    expect(Array.from(vocab[65] ?? [])).toEqual([65]);
    expect(fromBytes(vocab[257] ?? new Uint8Array())).toBe('hi!');
  });

  it('rejects a merge that refers to a token defined later', () => {
    expect(() => buildVocabBytes([[256, 97]])).toThrow(/Merge 0 \[256, 97\]/);
  });
});

describe.skipIf(!haveShakespeare)('trainBpe on Tiny Shakespeare (needs pnpm data:fetch)', () => {
  it('learns common words and names', () => {
    const text = readFileSync(SHAKESPEARE, 'utf8').slice(0, 300_000);
    const tokens = tokenStrings(trainBpe(text, { vocabSize: 1000 }).merges);
    for (const word of [' the', ' and', ' my', ' you', 'MENENIUS']) expect(tokens).toContain(word);
  });
});
