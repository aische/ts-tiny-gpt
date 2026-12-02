/**
 * Prepare a training dataset: clean → split → tokenizer → token ids.
 *
 *   pnpm data:prep --input data/raw/tinyshakespeare.txt --vocab 4000
 *   pnpm data:prep --input <file> --tok <tokenizer.json>      reuse a tokenizer
 *
 * Options: --out <dir> (default data/prepared/<input>-<N>k), --val 0.1,
 * --doc-separator '<string>' (JSON escapes allowed, e.g. '\n\n\n'), --val-docs N (with
 * --doc-separator: hold out exactly the last N documents instead of a fraction), and
 * --no-normalize-newlines, --no-strip-control, --no-nfc, --no-collapse-blank-lines.
 */
import { readFile } from 'node:fs/promises';
import { basename, extname, join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { writePreparedDataset } from '../src/node/fs-dataset';
import { loadTokenizer } from '../src/node/fs-tokenizer';
import { prepareDataset } from '../src/training/dataset';

const ROOT = join(import.meta.dirname, '..');

const { values } = parseArgs({
  options: {
    input: { type: 'string' },
    vocab: { type: 'string' },
    tok: { type: 'string' },
    out: { type: 'string' },
    val: { type: 'string', default: '0.1' },
    'doc-separator': { type: 'string' },
    'val-docs': { type: 'string' },
    'no-normalize-newlines': { type: 'boolean', default: false },
    'no-strip-control': { type: 'boolean', default: false },
    'no-nfc': { type: 'boolean', default: false },
    'no-collapse-blank-lines': { type: 'boolean', default: false },
  },
});

if (!values.input || (!values.vocab && !values.tok)) {
  console.error(
    'Usage: pnpm data:prep --input <text file> (--vocab <size> | --tok <tokenizer.json>) [--out <dir>]',
  );
  process.exit(1);
}

const input = resolve(values.input);
const vocab = values.vocab ? Number(values.vocab) : undefined;
const label = vocab ? (vocab % 1000 === 0 ? `${vocab / 1000}k` : String(vocab)) : 'tok';
const out = resolve(
  values.out ?? join(ROOT, 'data', 'prepared', `${basename(input, extname(input))}-${label}`),
);
const clean = {
  normalizeNewlines: !values['no-normalize-newlines'],
  stripControl: !values['no-strip-control'],
  nfc: !values['no-nfc'],
  collapseBlankLines: !values['no-collapse-blank-lines'],
};
const valFraction = Number(values.val);
const separator = values['doc-separator'];
const documentSeparator = separator === undefined ? null : (JSON.parse(`"${separator}"`) as string);
const valDocuments = values['val-docs'] === undefined ? undefined : Number(values['val-docs']);
const tokenizer = values.tok ? (await loadTokenizer(resolve(values.tok))).tokenizer : undefined;

const sourceBytes = await readFile(input);
const t0 = performance.now();
const prepared = prepareDataset(new TextDecoder().decode(sourceBytes), {
  clean,
  valFraction,
  ...(vocab !== undefined ? { vocabSize: vocab } : {}),
  ...(tokenizer ? { tokenizer } : {}),
  ...(documentSeparator !== null ? { documentSeparator } : {}),
  ...(valDocuments !== undefined ? { valDocuments } : {}),
});
const { manifest, manifestHash } = await writePreparedDataset(out, prepared, {
  sourceFile: relative(ROOT, input),
  sourceBytes,
  clean,
  // With --val-docs, the share of characters actually held out.
  valFraction: valDocuments !== undefined ? Number(prepared.info.valShare.toFixed(6)) : valFraction,
  documentSeparator,
  trainedTokenizer: !tokenizer,
});

const fmt = (n: number) => n.toLocaleString('en');
const { train, val } = manifest.files;
console.log(`Prepared ${relative(ROOT, out)} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
console.log(
  `  cleaning: ${fmt(manifest.cleaning.charsBefore)} → ${fmt(manifest.cleaning.charsAfter)} chars; ` +
    `split: ${manifest.split.mode}, ${manifest.split.trainDocuments} + ${manifest.split.valDocuments} documents`,
);
console.log(
  `  tokenizer: ${fmt(manifest.tokenizer.vocabSize)} tokens, ${tokenizer ? 'reused' : 'trained on the train split'}`,
);
console.log(
  `  train: ${fmt(train.tokens)} tokens (${(train.chars / train.tokens).toFixed(2)} chars/token)`,
);
console.log(
  `  val:   ${fmt(val.tokens)} tokens (${(val.chars / val.tokens).toFixed(2)} chars/token)`,
);
console.log(`  manifest sha256 ${manifestHash}`);
