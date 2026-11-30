import { readFile } from 'node:fs/promises';
import {
  fromJSON,
  parseTokenizerJSON,
  stringifyTokenizerJSON,
  type ToJSONOptions,
  type TokenizerJSON,
  toJSON,
} from '../tokenizer/serialize';
import type { Tokenizer } from '../tokenizer/tokenizer';
import { writeFileAtomic } from './fs-io';

export async function saveTokenizer(
  path: string,
  tok: Tokenizer,
  options: ToJSONOptions = {},
): Promise<void> {
  await writeFileAtomic(path, stringifyTokenizerJSON(toJSON(tok, options)));
}

/** Load a tokenizer; also returns the raw JSON for its metadata (e.g. `trainedOn`). */
export async function loadTokenizer(
  path: string,
): Promise<{ tokenizer: Tokenizer; json: TokenizerJSON }> {
  let value: unknown;
  try {
    value = JSON.parse(await readFile(path, 'utf8'));
  } catch (e) {
    throw new Error(`Could not read tokenizer ${path}: ${(e as Error).message}`);
  }
  const json = parseTokenizerJSON(value);
  return { tokenizer: fromJSON(json), json };
}
