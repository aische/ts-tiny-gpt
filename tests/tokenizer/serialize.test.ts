import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { loadTokenizer, saveTokenizer } from '../../src/node/fs-tokenizer';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import {
  fromJSON,
  stringifyTokenizerJSON,
  TokenizerFormatError,
  type TokenizerJSON,
  toJSON,
} from '../../src/tokenizer/serialize';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';

const CORPUS = `The king and the queen walked to the castle. ${END_OF_TEXT} The castle is cold;
the night is long. Ünïcödé, 日本語, 👋 and "quotes" \\ backslashes\ttabs.\n`.repeat(5);

// The corpus is small, so training stops early (no pair left that occurs twice): use tok.vocabSize.
const tok = new Tokenizer(trainBpe(CORPUS, { vocabSize: 400, specialTokens: [END_OF_TEXT] }));
const trainedOn = { file: 'data/raw/x.txt', sha256: 'ab'.repeat(32), bytes: 1234 };

/** A deep copy of the JSON that a test may tamper with. */
const fresh = (): TokenizerJSON => structuredClone(toJSON(tok, { trainedOn }));

describe('toJSON / fromJSON', () => {
  it('round-trips to a tokenizer that encodes identically', () => {
    const restored = fromJSON(JSON.parse(stringifyTokenizerJSON(fresh())));
    expect(restored.encode(CORPUS)).toEqual(tok.encode(CORPUS));
    expect(restored.vocabSize).toBe(tok.vocabSize);
    expect(restored.eotId).toBe(tok.eotId);
    expect(restored.pattern).toBe(tok.pattern);
  });

  it('records the format, metadata and a readable vocab listing', () => {
    const json = fresh();
    expect(json).toMatchObject({
      version: 1,
      type: 'byte-bpe',
      vocabSize: tok.vocabSize,
      trainedOn,
    });
    expect(json.specialTokens).toEqual({ [END_OF_TEXT]: tok.vocabSize - 1 });
    expect(json.vocab?.[104]).toBe('h');
    expect(json.vocab?.[tok.vocabSize - 1]).toBe(END_OF_TEXT);
    expect(Object.values(json.vocab ?? {})).toContain(' castle');
  });

  it('can leave out the vocab listing', () => {
    const json = toJSON(tok, { includeVocab: false });
    expect(json.vocab).toBeUndefined();
    expect(fromJSON(json).encode(CORPUS)).toEqual(tok.encode(CORPUS));
  });

  it('rejects a tampered vocab entry', () => {
    const json = fresh();
    (json.vocab as Record<string, string>)[300] = ' hacked';
    expect(() => fromJSON(json)).toThrow(
      /vocab entry 300 says " hacked", but the merges define it as/,
    );
  });

  it('rejects vocab entries that are not token ids', () => {
    const json = fresh();
    (json.vocab as Record<string, string>)[String(tok.vocabSize)] = 'x';
    expect(() => fromJSON(json)).toThrow(/which is not a token id/);
  });

  it('rejects an unknown version or type', () => {
    expect(() => fromJSON({ ...fresh(), version: 2 })).toThrow(/unsupported version 2/);
    expect(() => fromJSON({ ...fresh(), type: 'wordpiece' })).toThrow(/unsupported type/);
  });

  it('rejects a merge that refers to a token not defined yet', () => {
    const json = fresh();
    json.merges[0] = [300, 1];
    expect(() => fromJSON(json)).toThrow(TokenizerFormatError);
    expect(() => fromJSON(json)).toThrow(/Merge 0 \[300, 1\]/);
  });

  it('rejects a vocabSize that does not match the merges', () => {
    expect(() => fromJSON({ ...fresh(), vocabSize: tok.vocabSize + 1 })).toThrow(
      `vocabSize is ${tok.vocabSize + 1}`,
    );
  });

  it('rejects structurally broken files with a specific message', () => {
    const broken: [unknown, RegExp][] = [
      [null, /expected a JSON object/],
      [[], /expected a JSON object/],
      [{ ...fresh(), pattern: 3 }, /"pattern"/],
      [{ ...fresh(), merges: [[1, 2, 3]] }, /merge 0 must be a pair/],
      [{ ...fresh(), merges: 'x' }, /"merges" must be an array/],
      [{ ...fresh(), specialTokens: { a: 'b' } }, /"specialTokens"/],
      [{ ...fresh(), trainedOn: { file: 1 } }, /"trainedOn"/],
      [{ ...fresh(), vocab: { 1: 2 } }, /"vocab"/],
    ];
    for (const [value, message] of broken) {
      expect(() => fromJSON(value)).toThrow(TokenizerFormatError);
      expect(() => fromJSON(value)).toThrow(message);
    }
  });
});

describe('stringifyTokenizerJSON', () => {
  it('produces JSON that parses back to the same object', () => {
    const json = fresh();
    expect(JSON.parse(stringifyTokenizerJSON(json))).toEqual(json);
  });

  it('puts one merge per line', () => {
    const text = stringifyTokenizerJSON(fresh());
    expect(text).toMatch(/\n {4}\[\d+, \d+\],\n/);
    expect(text.split('\n').length).toBeLessThan(2 * 400 + 20);
  });

  it('handles empty merges and no optional fields', () => {
    const json = toJSON(new Tokenizer({ merges: [] }), { includeVocab: false });
    expect(JSON.parse(stringifyTokenizerJSON(json))).toEqual(json);
  });
});

describe('saveTokenizer / loadTokenizer', () => {
  const dirs: string[] = [];
  afterAll(async () => {
    for (const d of dirs) await rm(d, { recursive: true, force: true });
  });
  const tempDir = async () => {
    const d = await mkdtemp(join(tmpdir(), 'tok-test-'));
    dirs.push(d);
    return d;
  };

  it('saves to a new directory and loads an identical tokenizer with its metadata', async () => {
    const path = join(await tempDir(), 'nested', 'tok.json');
    await saveTokenizer(path, tok, { trainedOn });
    const { tokenizer, json } = await loadTokenizer(path);
    expect(tokenizer.encode(CORPUS)).toEqual(tok.encode(CORPUS));
    expect(json.trainedOn).toEqual(trainedOn);
    expect(await readFile(path, 'utf8')).toBe(stringifyTokenizerJSON(toJSON(tok, { trainedOn })));
  });

  it('reports which file could not be read', async () => {
    const dir = await tempDir();
    await expect(loadTokenizer(join(dir, 'missing.json'))).rejects.toThrow(/missing\.json/);
    await writeFile(join(dir, 'bad.json'), '{ not json');
    await expect(loadTokenizer(join(dir, 'bad.json'))).rejects.toThrow(/bad\.json/);
  });
});
