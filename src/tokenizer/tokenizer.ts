/**
 * Encoding text to token ids and decoding ids back to text, with exactly the
 * rules used in training (spec §4: "identical tokenization rules during
 * training and inference").
 *
 * Why encoding reproduces training: training merged pairs in a fixed order,
 * and the merge's position in that order is its *rank*. To encode a
 * pre-token, start from its bytes and keep merging the adjacent pair with the
 * lowest rank until no adjacent pair has a rank. Each merge creates a new
 * token, and every pair containing that token has a higher rank than the merge
 * that created it, because it was learned later. So merges are applied in
 * increasing rank order, the same order as in training, and the result is the
 * segmentation training ended with.
 */
import { mergePair } from './bpe-train';
import { fromBytes, GPT2_PATTERN, pretokenize, splitOnSpecial, toBytes } from './pretokenize';
import { BYTE_VOCAB_SIZE, buildVocabBytes, type Merge, pairKey } from './vocab';

export const END_OF_TEXT = '<|endoftext|>';

export interface TokenizerConfig {
  /** Learned merges in training order. Merge i creates token id 256 + i. */
  merges: readonly Merge[];
  /** Special token → id. Ids must follow the merges directly: 256 + merges.length, ... */
  specialTokens?: Readonly<Record<string, number>>;
  /** Pre-tokenizer regex used in training (default GPT-2's). */
  pattern?: string;
  /** How many pre-token encodings to cache before the cache is cleared. Default 10,000. */
  cacheSize?: number;
}

export interface EncodeOptions {
  /**
   * Turn special-token strings in the text into their ids (default true).
   * With false, "<|endoftext|>" in the text is encoded as ordinary characters,
   * which is what you want for untrusted input.
   */
  allowSpecial?: boolean;
}

/** Incremental decoder for streaming generated tokens (see `Tokenizer.decodeStream`). */
export interface DecodeStream {
  /** Add one token; returns the text that is now complete (may be empty). */
  push(id: number): string;
  /** Return any remaining text; incomplete UTF-8 at the end becomes U+FFFD. */
  flush(): string;
}

export class Tokenizer {
  readonly merges: readonly Merge[];
  readonly specialTokens: Readonly<Record<string, number>>;
  readonly pattern: string;
  /** Number of token ids: 256 bytes + merges + special tokens. */
  readonly vocabSize: number;
  /** Id of `<|endoftext|>`, or null if this tokenizer has no such token. */
  readonly eotId: number | null;

  /** pairKey(a, b) → rank (merge index). The merged token's id is 256 + rank. */
  private readonly ranks = new Map<number, number>();
  /** Bytes of every non-special token, by id. */
  private readonly vocabBytes: Uint8Array[];
  private readonly specialById = new Map<number, string>();
  private readonly specialStrings: string[];
  private readonly cache = new Map<string, readonly number[]>();
  private readonly cacheSize: number;

  constructor(config: TokenizerConfig) {
    const { merges, specialTokens = {}, pattern = GPT2_PATTERN, cacheSize = 10_000 } = config;
    this.merges = merges;
    this.pattern = pattern;
    this.cacheSize = cacheSize;
    this.vocabBytes = buildVocabBytes(merges); // also checks that merges are well-formed
    merges.forEach(([a, b], rank) => {
      this.ranks.set(pairKey(a, b), rank);
    });
    pretokenize('', pattern); // fail early on an invalid regex

    const firstSpecialId = BYTE_VOCAB_SIZE + merges.length;
    const entries = Object.entries(specialTokens);
    const ids = entries.map(([, id]) => id).sort((x, y) => x - y);
    if (!ids.every((id, i) => id === firstSpecialId + i)) {
      throw new Error(
        `Special token ids must be ${firstSpecialId}..${firstSpecialId + ids.length - 1} (right after the merges), got [${ids.join(', ')}]`,
      );
    }
    for (const [s, id] of entries) {
      if (s.length === 0) throw new Error('Special tokens must not be empty strings');
      this.specialById.set(id, s);
    }
    this.specialTokens = { ...specialTokens };
    this.specialStrings = entries.map(([s]) => s);
    this.vocabSize = firstSpecialId + entries.length;
    this.eotId = specialTokens[END_OF_TEXT] ?? null;
  }

  /** Encode text to token ids. */
  encode(text: string, options: EncodeOptions = {}): number[] {
    const { allowSpecial = true } = options;
    const out: number[] = [];
    for (const chunk of splitOnSpecial(text, allowSpecial ? this.specialStrings : [])) {
      if (chunk.special) {
        out.push(this.specialTokens[chunk.text] as number);
        continue;
      }
      for (const piece of pretokenize(chunk.text, this.pattern)) {
        for (const id of this.encodePiece(piece)) out.push(id);
      }
    }
    return out;
  }

  /** Encode one pre-token by applying merges lowest rank first (see the file comment). */
  private encodePiece(piece: string): readonly number[] {
    const cached = this.cache.get(piece);
    if (cached) return cached;

    let ids: number[] = Array.from(toBytes(piece));
    while (ids.length > 1) {
      let bestRank = Number.POSITIVE_INFINITY;
      for (let i = 0; i + 1 < ids.length; i++) {
        const rank = this.ranks.get(pairKey(ids[i] as number, ids[i + 1] as number));
        if (rank !== undefined && rank < bestRank) bestRank = rank;
      }
      if (bestRank === Number.POSITIVE_INFINITY) break;
      const [a, b] = this.merges[bestRank] as Merge;
      ids = mergePair(ids, a, b, BYTE_VOCAB_SIZE + bestRank);
    }

    // When full, start over instead of evicting least-recently-used entries.
    // Measured on Tiny Shakespeare: keeping LRU order (a Map delete + set on
    // every hit) made encoding ~6× slower, slower even than no cache at all.
    // Frequent words are back in the cache right after a clear anyway.
    if (this.cache.size >= this.cacheSize) this.cache.clear();
    this.cache.set(piece, ids);
    return ids;
  }

  /** Decode token ids to text. Bytes that aren't valid UTF-8 become U+FFFD. */
  decode(ids: readonly number[]): string {
    const parts = ids.map((id) => this.bytesOf(id));
    const bytes = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let offset = 0;
    for (const p of parts) {
      bytes.set(p, offset);
      offset += p.length;
    }
    return fromBytes(bytes);
  }

  /**
   * Decoder for tokens arriving one at a time, e.g. during generation.
   * A token can end in the middle of a multi-byte character (an emoji is 4
   * bytes and may be split over several tokens). The stream holds back such
   * partial characters until the rest arrives, instead of printing U+FFFD.
   */
  decodeStream(): DecodeStream {
    const decoder = new TextDecoder();
    return {
      push: (id) => decoder.decode(this.bytesOf(id), { stream: true }),
      flush: () => decoder.decode(),
    };
  }

  /** The bytes a token stands for (a copy). */
  tokenBytes(id: number): Uint8Array {
    return this.bytesOf(id).slice();
  }

  /**
   * Readable label for one token, for UIs and debugging. Bytes that aren't
   * valid UTF-8 on their own (part of a multi-byte character) are shown as ⟨0xE2⟩.
   */
  tokenToString(id: number): string {
    const special = this.specialById.get(id);
    if (special !== undefined) return special;
    const bytes = this.bytesOf(id);
    try {
      return strictDecoder.decode(bytes);
    } catch {
      return Array.from(bytes, (b) =>
        b >= 0x20 && b < 0x7f
          ? String.fromCharCode(b)
          : `⟨0x${b.toString(16).toUpperCase().padStart(2, '0')}⟩`,
      ).join('');
    }
  }

  private bytesOf(id: number): Uint8Array {
    const bytes = this.vocabBytes[id];
    if (bytes) return bytes;
    const special = this.specialById.get(id);
    if (special !== undefined) return toBytes(special);
    throw new RangeError(`Token id ${id} is outside the vocabulary (0..${this.vocabSize - 1})`);
  }
}

const strictDecoder = new TextDecoder('utf-8', { fatal: true });
