import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { countPretokens, mergePair, trainBpe } from '../../src/tokenizer/bpe-train';
import { toBytes } from '../../src/tokenizer/pretokenize';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';
import type { Merge } from '../../src/tokenizer/vocab';
import { Rng } from '../../src/util/rng';

const SHAKESPEARE = join(import.meta.dirname, '..', '..', 'data', 'raw', 'tinyshakespeare.txt');
const haveShakespeare = existsSync(SHAKESPEARE);

const CORPUS = `
The king and the queen walked to the castle. The queen said to the king:
"The castle is cold, and the night is long." The king laughed, and the knights
laughed with the king. ${END_OF_TEXT} It's 2024, and they're testing tokenizers:
tokenization, tokenized, tokenizing. Ünïcödé wörds, 日本語, emoji 👋👋 too.
`.repeat(4);

function train(text: string, vocabSize: number) {
  const result = trainBpe(text, { vocabSize, specialTokens: [END_OF_TEXT] });
  return { result, tok: new Tokenizer(result) };
}

/** Slow reference: replay every merge, in training order, on one pre-token. */
function replayMerges(piece: string, merges: readonly Merge[]): number[] {
  let ids = Array.from(toBytes(piece));
  merges.forEach(([a, b], rank) => {
    ids = mergePair(ids, a, b, 256 + rank);
  });
  return ids;
}

/** Random string of valid Unicode: ASCII, whitespace, accents, CJK, emoji. */
function randomText(rng: Rng, maxLen: number): string {
  const ranges: [number, number][] = [
    [0x20, 0x7e],
    [0x09, 0x0a],
    [0xc0, 0x17f],
    [0x4e00, 0x4fff],
    [0x1f300, 0x1faff],
  ];
  let s = '';
  const len = rng.int(maxLen + 1);
  for (let i = 0; i < len; i++) {
    const [lo, hi] = ranges[rng.int(ranges.length)] as [number, number];
    s += String.fromCodePoint(lo + rng.int(hi - lo + 1));
  }
  return s;
}

describe('Tokenizer encode / decode', () => {
  const { result, tok } = train(CORPUS, 450);

  it('encodes every pre-token exactly as replaying the merges in training order would', () => {
    for (const piece of countPretokens(CORPUS, { specialTokens: [END_OF_TEXT] }).keys()) {
      expect(tok.encode(piece)).toEqual(replayMerges(piece, result.merges));
    }
  });

  it('encodes the training text to the token count the trainer reports', () => {
    const ids = tok.encode(CORPUS);
    const specials = ids.filter((id) => id === tok.eotId).length;
    expect(specials).toBe(4);
    expect(ids.length - specials).toBe(result.tokenCount);
  });

  it('round-trips the training text', () => {
    expect(tok.decode(tok.encode(CORPUS))).toBe(CORPUS);
  });

  it('round-trips random Unicode text, including words never seen in training', () => {
    const rng = new Rng('tokenizer-fuzz');
    for (let i = 0; i < 300; i++) {
      const s = randomText(rng, 40);
      expect(tok.decode(tok.encode(s))).toBe(s);
    }
    for (const s of ['Zyxquor', '🙂', ' unseenword', '\r\n\t', '', 'ÆØÅ ﬁ ½']) {
      expect(tok.decode(tok.encode(s))).toBe(s);
    }
  });

  it('only produces ids inside the vocabulary', () => {
    const ids = tok.encode(`${CORPUS} new words 🦀 ${END_OF_TEXT}`);
    expect(ids.every((id) => Number.isInteger(id) && id >= 0 && id < tok.vocabSize)).toBe(true);
  });

  it('uses learned tokens for frequent words', () => {
    expect(tok.encode(' king')).toHaveLength(1);
    expect(tok.tokenToString(tok.encode(' castle')[0] ?? -1)).toBe(' castle');
  });

  it('encodes special tokens as their id, or as plain text when allowSpecial is false', () => {
    expect(tok.eotId).toBe(tok.vocabSize - 1);
    expect(tok.encode(`a${END_OF_TEXT}b`)).toEqual([97, tok.eotId, 98]);

    const plain = tok.encode(END_OF_TEXT, { allowSpecial: false });
    expect(plain).not.toContain(tok.eotId);
    expect(plain.length).toBeGreaterThan(1);
    expect(tok.decode(plain)).toBe(END_OF_TEXT);
  });

  it('gives the same result with a cold cache, a warm cache and a tiny cache', () => {
    const text = `${CORPUS} extra text`;
    const cold = new Tokenizer(result).encode(text);
    expect(tok.encode(text)).toEqual(cold);
    expect(tok.encode(text)).toEqual(cold); // now fully cached
    expect(new Tokenizer({ ...result, cacheSize: 2 }).encode(text)).toEqual(cold);
  });

  it('rejects ids outside the vocabulary when decoding', () => {
    expect(() => tok.decode([tok.vocabSize])).toThrow(RangeError);
    expect(() => tok.decode([-1])).toThrow(RangeError);
    expect(() => tok.decode([1.5])).toThrow(RangeError);
  });

  it('decodes invalid byte sequences to U+FFFD', () => {
    expect(tok.decode([0xf0, 0x9f])).toBe('�'); // first half of an emoji
  });
});

describe('Tokenizer streaming and inspection', () => {
  // Trained on ASCII only, so é and 👋 stay split into single-byte tokens.
  const { tok } = train('hello hello world world hello'.repeat(5), 270);

  it('streams text one token at a time without breaking multi-byte characters', () => {
    const text = 'héllo 👋 world';
    const ids = tok.encode(text);
    const stream = tok.decodeStream();
    const pieces = ids.map((id) => stream.push(id));
    pieces.push(stream.flush());
    expect(pieces.join('')).toBe(text);
    expect(pieces.some((p) => p.includes('�'))).toBe(false);
    expect(pieces).toContain(''); // some pushes had to wait for the rest of a character
  });

  it('flushes an incomplete character as U+FFFD', () => {
    const stream = tok.decodeStream();
    expect(stream.push(0xf0)).toBe('');
    expect(stream.flush()).toBe('�');
  });

  it('labels tokens readably, escaping bytes that are not valid UTF-8 alone', () => {
    expect(tok.tokenToString(104)).toBe('h');
    expect(tok.tokenToString(0x0a)).toBe('\n');
    expect(tok.tokenToString(0xe2)).toBe('⟨0xE2⟩');
    expect(tok.tokenToString(tok.eotId ?? -1)).toBe(END_OF_TEXT);
    expect(tok.tokenToString(tok.encode(' hello')[0] ?? -1)).toBe(' hello');
  });

  it('returns a copy of token bytes', () => {
    const bytes = tok.tokenBytes(104);
    bytes[0] = 0;
    expect(Array.from(tok.tokenBytes(104))).toEqual([104]);
  });
});

describe('Tokenizer construction', () => {
  it('works with no merges and no special tokens (pure byte-level)', () => {
    const tok = new Tokenizer({ merges: [] });
    expect(tok.vocabSize).toBe(256);
    expect(tok.eotId).toBeNull();
    expect(tok.encode('hi')).toEqual([104, 105]);
    expect(tok.encode(END_OF_TEXT)).toHaveLength(END_OF_TEXT.length);
  });

  it('rejects special token ids that do not directly follow the merges', () => {
    expect(() => new Tokenizer({ merges: [], specialTokens: { [END_OF_TEXT]: 300 } })).toThrow(
      /must be 256\.\.256/,
    );
    expect(
      () => new Tokenizer({ merges: [], specialTokens: { '<|a|>': 256, '<|b|>': 256 } }),
    ).toThrow(/Special token ids/);
  });

  it('rejects malformed merges and patterns', () => {
    expect(() => new Tokenizer({ merges: [[300, 1]] })).toThrow(/Merge 0/);
    expect(() => new Tokenizer({ merges: [], pattern: '(' })).toThrow(SyntaxError);
  });
});

describe.skipIf(!haveShakespeare)('Tokenizer on Tiny Shakespeare (needs pnpm data:fetch)', () => {
  const text = haveShakespeare ? readFileSync(SHAKESPEARE, 'utf8') : '';

  it('matches training exactly and encodes the whole corpus quickly', () => {
    const { result, tok } = train(text, 2000);

    for (const piece of countPretokens(text).keys()) {
      expect(tok.encode(piece)).toEqual(replayMerges(piece, result.merges));
    }

    const t0 = performance.now();
    const ids = tok.encode(text);
    const ms = performance.now() - t0;
    expect(ids).toHaveLength(result.tokenCount);
    expect(tok.decode(ids)).toBe(text);
    expect(ms).toBeLessThan(5000);
  });
});
