import { describe, expect, it } from 'vitest';
import {
  fromBytes,
  GPT2_PATTERN,
  pretokenize,
  splitOnSpecial,
  toBytes,
} from '../../src/tokenizer/pretokenize';
import { Rng } from '../../src/util/rng';

/** Strings that exercise every branch of the pattern and of UTF-8. */
const TRICKY = [
  '',
  ' ',
  'Hello, world!',
  "It's, they're, we've, I'm, you'll, he'd, don't",
  'café naïve résumé Ærø', // precomposed accents
  'cafe\u0301', // decomposed accent (combining mark)
  '日本語のテキスト、そして中文。',
  'emoji 👋 and family 👩‍👩‍👧 and flag 🇳🇱!',
  'tabs\tand\ttabs',
  'windows\r\nline\r\nendings\r\n',
  'many    spaces   between',
  '  leading and trailing  ',
  '\n\n\nnewlines\n\n',
  'numbers 3.14159 and 1,000,000 and ½ ²',
  '<|endoftext|>',
  'MIXED case WORDS',
  'x',
];

describe('pretokenize', () => {
  it('splits a sentence the way GPT-2 does', () => {
    expect(pretokenize("Hello, world! It's 2024.")).toEqual([
      'Hello',
      ',',
      ' world',
      '!',
      ' It',
      "'s",
      ' 2024',
      '.',
    ]);
  });

  it('reproduces the input exactly when the chunks are joined', () => {
    for (const s of TRICKY) expect(pretokenize(s).join('')).toBe(s);
  });

  it('round-trips random strings over a mixed alphabet', () => {
    const alphabet = [...'aZé ,.!?\'"-\n\t\r09日👋', '\u0301', '👩‍👧', '  ', "'s", "'LL"];
    const rng = new Rng('pretokenize-fuzz');
    for (let i = 0; i < 500; i++) {
      const len = rng.int(30);
      let s = '';
      for (let j = 0; j < len; j++) s += alphabet[rng.int(alphabet.length)];
      expect(pretokenize(s).join('')).toBe(s);
    }
  });

  it('returns nothing for empty text', () => {
    expect(pretokenize('')).toEqual([]);
  });

  it('attaches one leading space to words, numbers and punctuation', () => {
    expect(pretokenize('a b 12 ...')).toEqual(['a', ' b', ' 12', ' ...']);
  });

  it('leaves the last space of a run to the next word', () => {
    expect(pretokenize('a   b')).toEqual(['a', '  ', ' b']);
    expect(pretokenize('a  ')).toEqual(['a', '  ']);
  });

  it('never attaches newlines or tabs to words', () => {
    expect(pretokenize('a\nb')).toEqual(['a', '\n', 'b']);
    expect(pretokenize('a\tb')).toEqual(['a', '\t', 'b']);
    expect(pretokenize('a\r\nb')).toEqual(['a', '\r', '\n', 'b']);
    // A blank line: `\s+(?!\S)` takes the first newline, plain `\s+` the last.
    expect(pretokenize('a:\n\nb')).toEqual(['a', ':', '\n', '\n', 'b']);
  });

  it('splits lowercase contractions but not uppercase ones (GPT-2 quirk)', () => {
    expect(pretokenize("we'll")).toEqual(['we', "'ll"]);
    expect(pretokenize("IT'S")).toEqual(['IT', "'", 'S']);
  });

  it('keeps an emoji sequence and adjacent punctuation together', () => {
    expect(pretokenize('hi 👩‍👩‍👧!')).toEqual(['hi', ' 👩‍👩‍👧!']);
  });

  it('splits letters from digits', () => {
    expect(pretokenize('abc123def')).toEqual(['abc', '123', 'def']);
  });

  it('splits a decomposed accent off its letter (normalize to NFC first)', () => {
    expect(pretokenize('cafe\u0301')).toEqual(['cafe', '\u0301']);
    expect(pretokenize('cafe\u0301'.normalize('NFC'))).toEqual(['café']);
  });

  it('accepts a custom pattern', () => {
    expect(pretokenize('ab cd', '\\S+|\\s+')).toEqual(['ab', ' ', 'cd']);
  });

  it('throws instead of dropping text a custom pattern does not cover', () => {
    expect(() => pretokenize('ab cd', '\\S+')).toThrow(/does not cover text at index 2/);
    expect(() => pretokenize('ab!', '[a-z]+')).toThrow(/index 2/);
  });

  it('exports the GPT-2 pattern as a plain string, so it can be saved with the tokenizer', () => {
    expect(typeof GPT2_PATTERN).toBe('string');
    expect(() => new RegExp(GPT2_PATTERN, 'gu')).not.toThrow();
  });
});

describe('splitOnSpecial', () => {
  const EOT = '<|endoftext|>';

  it('keeps special tokens whole and the text around them unchanged', () => {
    expect(splitOnSpecial(`one${EOT} two`, [EOT])).toEqual([
      { text: 'one', special: false },
      { text: EOT, special: true },
      { text: ' two', special: false },
    ]);
  });

  it('handles specials at the edges and next to each other', () => {
    expect(splitOnSpecial(`${EOT}${EOT}a${EOT}`, [EOT])).toEqual([
      { text: EOT, special: true },
      { text: EOT, special: true },
      { text: 'a', special: false },
      { text: EOT, special: true },
    ]);
  });

  it('prefers the longest special token when one is a prefix of another', () => {
    expect(splitOnSpecial('x<|end|>y<|endoftext|>', ['<|end|>', '<|endoftext|>'])).toEqual([
      { text: 'x', special: false },
      { text: '<|end|>', special: true },
      { text: 'y', special: false },
      { text: '<|endoftext|>', special: true },
    ]);
    expect(splitOnSpecial('<|a|><|ab|>', ['<|a', '<|ab|>']).map((c) => c.text)).toEqual([
      '<|a',
      '|>',
      '<|ab|>',
    ]);
  });

  it('treats regex characters in special tokens literally', () => {
    expect(splitOnSpecial('a.*b', ['.*'])).toEqual([
      { text: 'a', special: false },
      { text: '.*', special: true },
      { text: 'b', special: false },
    ]);
  });

  it('returns the whole text when there are no specials, and nothing for empty text', () => {
    expect(splitOnSpecial('plain', [])).toEqual([{ text: 'plain', special: false }]);
    expect(splitOnSpecial('plain', [''])).toEqual([{ text: 'plain', special: false }]);
    expect(splitOnSpecial('', [EOT])).toEqual([]);
  });

  it('reproduces the input when the chunks are joined', () => {
    for (const s of TRICKY) {
      const joined = splitOnSpecial(`${s}${EOT}${s}`, [EOT])
        .map((c) => c.text)
        .join('');
      expect(joined).toBe(`${s}${EOT}${s}`);
    }
  });
});

describe('toBytes / fromBytes', () => {
  it('round-trips all test strings', () => {
    for (const s of TRICKY) expect(fromBytes(toBytes(s))).toBe(s);
  });

  it('produces UTF-8: 1 byte for ASCII, 2 for é, 3 for 日, 4 for 👋', () => {
    expect(Array.from(toBytes('a'))).toEqual([0x61]);
    expect(Array.from(toBytes('é'))).toEqual([0xc3, 0xa9]);
    expect(toBytes('日')).toHaveLength(3);
    expect(Array.from(toBytes('👋'))).toEqual([0xf0, 0x9f, 0x91, 0x8b]);
  });

  it('decodes invalid UTF-8 to U+FFFD instead of throwing', () => {
    expect(fromBytes(new Uint8Array([0x61, 0xff, 0x62]))).toBe('a\uFFFDb');
    expect(fromBytes(new Uint8Array([0xf0, 0x9f]))).toBe('\uFFFD'); // truncated emoji
  });

  it('encodes a lone surrogate as U+FFFD (invalid Unicode does not round-trip)', () => {
    expect(fromBytes(toBytes('\uD800'))).toBe('\uFFFD');
  });
});
