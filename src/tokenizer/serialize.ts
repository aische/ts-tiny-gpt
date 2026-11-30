/**
 * The `tokenizer.json` format (.notes/decisions.md D-7).
 *
 * The merges are the source of truth: they fully define the vocabulary. The
 * optional `vocab` listing (id → readable token) is only for people reading
 * the file. On load it's checked against the merges, so a hand-edited listing
 * can't silently disagree with what the tokenizer actually does.
 */
import { Tokenizer } from './tokenizer';
import type { Merge } from './vocab';

export const TOKENIZER_FORMAT_VERSION = 1;

/** Where a tokenizer was trained, so datasets and checkpoints can be traced back. */
export interface TrainedOn {
  file: string;
  sha256: string;
  bytes: number;
}

export interface TokenizerJSON {
  version: number;
  type: 'byte-bpe';
  pattern: string;
  vocabSize: number;
  specialTokens: Record<string, number>;
  trainedOn?: TrainedOn;
  merges: [number, number][];
  /** Informational: id → token as shown by `Tokenizer.tokenToString`. */
  vocab?: Record<string, string>;
}

export class TokenizerFormatError extends Error {
  override name = 'TokenizerFormatError';
}

export interface ToJSONOptions {
  trainedOn?: TrainedOn;
  /** Include the readable `vocab` listing (default true). */
  includeVocab?: boolean;
}

export function toJSON(tok: Tokenizer, options: ToJSONOptions = {}): TokenizerJSON {
  const { trainedOn, includeVocab = true } = options;
  const json: TokenizerJSON = {
    version: TOKENIZER_FORMAT_VERSION,
    type: 'byte-bpe',
    pattern: tok.pattern,
    vocabSize: tok.vocabSize,
    specialTokens: { ...tok.specialTokens },
    merges: tok.merges.map(([a, b]): [number, number] => [a, b]),
  };
  if (trainedOn) json.trainedOn = { ...trainedOn };
  if (includeVocab) {
    json.vocab = {};
    for (let id = 0; id < tok.vocabSize; id++) json.vocab[id] = tok.tokenToString(id);
  }
  return json;
}

/** Validate a parsed `tokenizer.json` and build the tokenizer it describes. */
export function fromJSON(value: unknown): Tokenizer {
  const json = parseTokenizerJSON(value);
  let tok: Tokenizer;
  try {
    tok = new Tokenizer({
      merges: json.merges,
      specialTokens: json.specialTokens,
      pattern: json.pattern,
    });
  } catch (e) {
    throw new TokenizerFormatError(`Invalid tokenizer: ${(e as Error).message}`);
  }
  if (tok.vocabSize !== json.vocabSize) {
    throw new TokenizerFormatError(
      `vocabSize is ${json.vocabSize}, but the merges and special tokens give ${tok.vocabSize}`,
    );
  }
  for (const [key, shown] of Object.entries(json.vocab ?? {})) {
    const id = Number(key);
    if (!Number.isInteger(id) || id < 0 || id >= tok.vocabSize) {
      throw new TokenizerFormatError(`vocab has an entry for "${key}", which is not a token id`);
    }
    const actual = tok.tokenToString(id);
    if (actual !== shown) {
      throw new TokenizerFormatError(
        `vocab entry ${id} says ${JSON.stringify(shown)}, but the merges define it as ${JSON.stringify(actual)}`,
      );
    }
  }
  return tok;
}

/** Check the structure and types of a parsed `tokenizer.json`. */
export function parseTokenizerJSON(value: unknown): TokenizerJSON {
  const fail = (msg: string): never => {
    throw new TokenizerFormatError(`Invalid tokenizer.json: ${msg}`);
  };
  const isInt = (x: unknown): x is number => Number.isInteger(x);
  const isRecord = (x: unknown): x is Record<string, unknown> =>
    typeof x === 'object' && x !== null && !Array.isArray(x);

  if (!isRecord(value)) return fail('expected a JSON object');
  const { version, type, pattern, vocabSize, specialTokens, trainedOn, merges, vocab } = value;

  if (version !== TOKENIZER_FORMAT_VERSION) {
    return fail(
      `unsupported version ${JSON.stringify(version)} (expected ${TOKENIZER_FORMAT_VERSION})`,
    );
  }
  if (type !== 'byte-bpe') return fail(`unsupported type ${JSON.stringify(type)}`);
  if (typeof pattern !== 'string') return fail('"pattern" must be a string');
  if (!isInt(vocabSize)) return fail('"vocabSize" must be an integer');
  if (!isRecord(specialTokens) || !Object.values(specialTokens).every(isInt)) {
    return fail('"specialTokens" must map strings to integer ids');
  }
  if (!Array.isArray(merges)) return fail('"merges" must be an array');
  merges.forEach((m, i) => {
    if (!Array.isArray(m) || m.length !== 2 || !isInt(m[0]) || !isInt(m[1])) {
      fail(`merge ${i} must be a pair of integer ids, got ${JSON.stringify(m)}`);
    }
  });
  if (trainedOn !== undefined) {
    if (
      !isRecord(trainedOn) ||
      typeof trainedOn.file !== 'string' ||
      typeof trainedOn.sha256 !== 'string' ||
      !isInt(trainedOn.bytes)
    ) {
      return fail('"trainedOn" must be { file: string, sha256: string, bytes: integer }');
    }
  }
  if (vocab !== undefined) {
    if (!isRecord(vocab) || !Object.values(vocab).every((v) => typeof v === 'string')) {
      return fail('"vocab" must map ids to strings');
    }
  }
  return value as unknown as TokenizerJSON;
}

/**
 * Serialize with one merge and one vocab entry per line. Plain
 * `JSON.stringify(json, null, 2)` would put every number of every merge on its
 * own line (32,000 lines for 8k merges). This layout keeps the file readable
 * and diffable.
 */
export function stringifyTokenizerJSON(json: TokenizerJSON): string {
  const fields: string[] = [];
  const add = (key: string, body: string) => fields.push(`  ${JSON.stringify(key)}: ${body}`);
  const block = (open: string, close: string, lines: string[]) =>
    lines.length === 0 ? `${open}${close}` : `${open}\n${lines.join(',\n')}\n  ${close}`;

  add('version', JSON.stringify(json.version));
  add('type', JSON.stringify(json.type));
  add('pattern', JSON.stringify(json.pattern));
  add('vocabSize', JSON.stringify(json.vocabSize));
  add('specialTokens', JSON.stringify(json.specialTokens));
  if (json.trainedOn) add('trainedOn', JSON.stringify(json.trainedOn));
  add(
    'merges',
    block(
      '[',
      ']',
      json.merges.map((m: Merge) => `    [${m[0]}, ${m[1]}]`),
    ),
  );
  if (json.vocab) {
    const lines = Object.entries(json.vocab).map(
      ([id, s]) => `    ${JSON.stringify(id)}: ${JSON.stringify(s)}`,
    );
    add('vocab', block('{', '}', lines));
  }
  return `{\n${fields.join(',\n')}\n}\n`;
}
