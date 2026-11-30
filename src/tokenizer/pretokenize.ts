/**
 * Pre-tokenization: split text into word-like chunks before BPE runs.
 *
 * BPE merges are learned and applied *within* each chunk, never across chunk
 * boundaries. So " the" can become one token, but "the." can never fuse the
 * word with the punctuation after it. This keeps the vocabulary made of
 * reusable pieces instead of arbitrary byte runs that happen to be frequent.
 *
 * The pattern is GPT-2's. It produces chunks of these kinds:
 *   - English contraction suffixes: 's 't 're 've 'm 'll 'd
 *   - letters, numbers, or other symbols, each optionally led by ONE space, e.g. " world", " 2024", " ..."
 *   - whitespace runs
 *
 * Joining the chunks always gives back the input exactly (enforced below).
 */

/**
 * GPT-2's pre-tokenization pattern (compiled with flags `gu`).
 *
 * Quirks kept on purpose, to match GPT-2:
 * - Contractions are case-sensitive: "IT'S" splits as "IT", "'", "S".
 * - `\s+(?!\S)` leaves the last space of a run for the next word:
 *   "a   b" → "a", "  ", " b". That way " b" looks like any other word with a leading space.
 * - Only a plain space (U+0020) attaches to a word; a newline or tab never does.
 * - Combining marks (\p{M}) aren't letters, so decomposed "é" (e + U+0301) splits.
 *   Normalize text to NFC before training (see issue 501).
 */
export const GPT2_PATTERN =
  "'(?:s|t|re|ve|m|ll|d)| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

const compiled = new Map<string, RegExp>();

function compile(pattern: string): RegExp {
  let re = compiled.get(pattern);
  if (!re) {
    re = new RegExp(pattern, 'gu');
    compiled.set(pattern, re);
  }
  return re;
}

/**
 * Split text into pre-tokens. Throws if the pattern skips any part of the text,
 * because skipped characters would silently vanish from the token stream.
 */
export function pretokenize(text: string, pattern: string = GPT2_PATTERN): string[] {
  const out: string[] = [];
  let pos = 0;
  for (const m of text.matchAll(compile(pattern))) {
    if (m.index !== pos) throw uncovered(text, pos, pattern);
    if (m[0].length === 0)
      throw new Error(`Pre-tokenizer pattern matched an empty string at ${pos}`);
    out.push(m[0]);
    pos += m[0].length;
  }
  if (pos !== text.length) throw uncovered(text, pos, pattern);
  return out;
}

function uncovered(text: string, pos: number, pattern: string): Error {
  const snippet = JSON.stringify(text.slice(pos, pos + 20));
  return new Error(
    `Pre-tokenizer pattern /${pattern}/ does not cover text at index ${pos}: ${snippet}`,
  );
}

/** A piece of text after splitting out special tokens. */
export interface TextChunk {
  text: string;
  /** True if `text` is exactly one of the special tokens. */
  special: boolean;
}

/**
 * Split text around special tokens such as `<|endoftext|>`, so they're kept whole
 * instead of being pre-tokenized into `<|`, `endoftext`, `|>`.
 *
 * Matches the longest special token first when one is a prefix of another.
 * Returns only non-empty chunks; joining their text gives back the input.
 */
export function splitOnSpecial(text: string, specials: readonly string[]): TextChunk[] {
  if (text.length === 0) return [];
  const nonEmpty = specials.filter((s) => s.length > 0);
  if (nonEmpty.length === 0) return [{ text, special: false }];

  const alternatives = [...nonEmpty].sort((a, b) => b.length - a.length).map(escapeRegExp);
  const re = new RegExp(alternatives.join('|'), 'g');

  const out: TextChunk[] = [];
  let pos = 0;
  for (const m of text.matchAll(re)) {
    if (m.index > pos) out.push({ text: text.slice(pos, m.index), special: false });
    out.push({ text: m[0], special: true });
    pos = m.index + m[0].length;
  }
  if (pos < text.length) out.push({ text: text.slice(pos), special: false });
  return out;
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

const encoder = new TextEncoder();
const decoder = new TextDecoder(); // non-fatal: invalid byte sequences decode to U+FFFD

/**
 * UTF-8 bytes of a string. BPE starts from these 256 byte values, which is why
 * any text can be encoded and there's never an "unknown" token.
 *
 * Note: a lone UTF-16 surrogate isn't valid Unicode and is encoded as U+FFFD,
 * so such strings don't round-trip. Real text never contains them.
 */
export function toBytes(s: string): Uint8Array {
  return encoder.encode(s);
}

/** Decode UTF-8 bytes to a string. Invalid sequences become U+FFFD. */
export function fromBytes(bytes: Uint8Array): string {
  return decoder.decode(bytes);
}
