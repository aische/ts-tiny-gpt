/**
 * Tokenizer command line.
 *
 *   pnpm tok train   --input data/raw/tinyshakespeare.txt --vocab 4000 [--out path] [--min-frequency 2]
 *   pnpm tok encode  --tok path [text ...]      (reads stdin when no text is given)
 *   pnpm tok decode  --tok path id id ...
 *   pnpm tok inspect --tok path [--top 20] [--file path]
 */
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { basename, extname, join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { loadTokenizer, saveTokenizer } from '../src/node/fs-tokenizer';
import { trainBpe } from '../src/tokenizer/bpe-train';
import { GPT2_PATTERN } from '../src/tokenizer/pretokenize';
import { END_OF_TEXT, Tokenizer } from '../src/tokenizer/tokenizer';

const ROOT = join(import.meta.dirname, '..');
const USAGE = `Usage:
  pnpm tok train   --input <text file> --vocab <size> [--out <path>] [--min-frequency <n>]
  pnpm tok encode  --tok <tokenizer.json> [text ...]   (stdin when no text)
  pnpm tok decode  --tok <tokenizer.json> <id> <id> ...
  pnpm tok inspect --tok <tokenizer.json> [--top <n>] [--file <text file>]`;

const fmt = (n: number) => n.toLocaleString('en');
const useColor = process.stdout.isTTY && !process.env.NO_COLOR;

/** Show a token so whitespace is visible: newline as ↵, tab as →. */
const visible = (s: string) => s.replace(/\n/g, '↵').replace(/\t/g, '→');

async function train(args: string[]) {
  const { values } = parseArgs({
    args,
    options: {
      input: { type: 'string' },
      vocab: { type: 'string' },
      out: { type: 'string' },
      'min-frequency': { type: 'string', default: '2' },
    },
  });
  if (!values.input || !values.vocab) throw new UsageError('train needs --input and --vocab');
  const vocabSize = parseIntArg(values.vocab, '--vocab');
  const minFrequency = parseIntArg(values['min-frequency'], '--min-frequency');
  const input = resolve(values.input);
  const sizeLabel = vocabSize % 1000 === 0 ? `${vocabSize / 1000}k` : String(vocabSize);
  const out = resolve(
    values.out ??
      join(ROOT, 'data', 'tokenizers', `${basename(input, extname(input))}-${sizeLabel}.json`),
  );

  const bytes = await readFile(input);
  const text = new TextDecoder().decode(bytes);
  console.log(
    `Training on ${relative(ROOT, input)} (${fmt(bytes.length)} bytes), vocab ${fmt(vocabSize)}`,
  );

  // Bytes of every token so far, grown by one entry per merge, to label progress.
  const tokenBytes: Uint8Array[] = Array.from({ length: 256 }, (_, b) => Uint8Array.of(b));
  const t0 = performance.now();
  let lastPrint = 0;
  const result = trainBpe(text, {
    vocabSize,
    minFrequency,
    specialTokens: [END_OF_TEXT],
    onProgress: ({ step, total, count, pair }) => {
      const left = tokenBytes[pair[0]] as Uint8Array;
      const right = tokenBytes[pair[1]] as Uint8Array;
      const merged = new Uint8Array(left.length + right.length);
      merged.set(left);
      merged.set(right, left.length);
      tokenBytes.push(merged);

      const now = performance.now();
      const due = process.stdout.isTTY ? now - lastPrint > 100 : step % 1000 === 0;
      if (!due && step !== total) return;
      lastPrint = now;
      const rate = Math.round(step / ((now - t0) / 1000));
      const latest = visible(new TextDecoder().decode(merged));
      const line = `  merge ${fmt(step)}/${fmt(total)}  ${fmt(rate)}/s  count ${fmt(count)}  latest ${JSON.stringify(latest)}`;
      if (process.stdout.isTTY) process.stdout.write(`\r\x1b[K${line}`);
      else console.log(line);
    },
  });
  if (process.stdout.isTTY) process.stdout.write('\n');
  const seconds = (performance.now() - t0) / 1000;

  const tok = new Tokenizer(result);
  await saveTokenizer(out, tok, {
    trainedOn: {
      file: relative(ROOT, input),
      sha256: createHash('sha256').update(bytes).digest('hex'),
      bytes: bytes.length,
    },
  });

  if (result.vocabSize < vocabSize) {
    console.log(
      `Stopped early: no pair occurs ${minFrequency}+ times after ${fmt(result.merges.length)} merges.`,
    );
  }
  console.log(
    `Done in ${seconds.toFixed(1)} s: ${fmt(result.vocabSize)} tokens (${fmt(result.merges.length)} merges + ${END_OF_TEXT}).`,
  );
  console.log(
    `Training text: ${fmt(result.tokenCount)} tokens, ${(bytes.length / result.tokenCount).toFixed(2)} bytes/token.`,
  );
  console.log(`Saved ${relative(ROOT, out)}`);
}

async function encode(args: string[]) {
  const { values, positionals } = parseArgs({
    args,
    options: { tok: { type: 'string' } },
    allowPositionals: true,
  });
  const { tokenizer } = await loadTokenizer(requireTok(values.tok));
  const text = positionals.length > 0 ? positionals.join(' ') : await readStdin();
  const ids = tokenizer.encode(text);

  const pieces = ids.map((id) => visible(tokenizer.tokenToString(id)));
  if (useColor) {
    const colors = [24, 58, 89, 22]; // 256-colour backgrounds, alternating per token
    console.log(
      pieces.map((p, i) => `\x1b[48;5;${colors[i % colors.length]}m${p}\x1b[0m`).join(''),
    );
  } else {
    console.log(pieces.join('|'));
  }
  const nBytes = new TextEncoder().encode(text).length;
  console.log(
    `${fmt(ids.length)} tokens, ${fmt(nBytes)} bytes, ${(nBytes / Math.max(ids.length, 1)).toFixed(2)} bytes/token`,
  );
  console.log(ids.join(' '));
}

async function decode(args: string[]) {
  const { values, positionals } = parseArgs({
    args,
    options: { tok: { type: 'string' } },
    allowPositionals: true,
  });
  const { tokenizer } = await loadTokenizer(requireTok(values.tok));
  const ids = positionals
    .flatMap((p) => p.split(/[\s,]+/).filter(Boolean))
    .map((p) => parseIntArg(p, 'id'));
  process.stdout.write(`${tokenizer.decode(ids)}\n`);
}

async function inspect(args: string[]) {
  const { values } = parseArgs({
    args,
    options: {
      tok: { type: 'string' },
      top: { type: 'string', default: '20' },
      file: { type: 'string' },
    },
  });
  const path = requireTok(values.tok);
  const top = parseIntArg(values.top, '--top');
  const { tokenizer: tok, json } = await loadTokenizer(path);

  console.log(`Tokenizer ${relative(ROOT, resolve(path))}`);
  console.log(
    `  vocab size     ${fmt(tok.vocabSize)} (256 bytes + ${fmt(tok.merges.length)} merges + ${Object.keys(tok.specialTokens).length} special)`,
  );
  console.log(`  special tokens ${JSON.stringify(tok.specialTokens)}`);
  console.log(`  pattern        ${tok.pattern === GPT2_PATTERN ? 'GPT-2' : tok.pattern}`);
  if (json.trainedOn) {
    const t = json.trainedOn;
    console.log(
      `  trained on     ${t.file} (${fmt(t.bytes)} bytes, sha256 ${t.sha256.slice(0, 12)}…)`,
    );
  }

  const label = (id: number) => JSON.stringify(tok.tokenToString(id));
  const mergeIds = tok.merges.map((_, i) => 256 + i);
  const longest = [...mergeIds].sort(
    (a, b) => tok.tokenBytes(b).length - tok.tokenBytes(a).length || a - b,
  );
  console.log(`\nLongest ${top} tokens:\n  ${longest.slice(0, top).map(label).join('  ')}`);
  console.log(`\nFirst ${top} merges:\n  ${mergeIds.slice(0, top).map(label).join('  ')}`);
  console.log(`\nLast ${top} merges:\n  ${mergeIds.slice(-top).map(label).join('  ')}`);

  if (values.file) {
    const bytes = await readFile(resolve(values.file));
    const ids = tok.encode(new TextDecoder().decode(bytes));
    const counts = new Map<number, number>();
    for (const id of ids) counts.set(id, (counts.get(id) ?? 0) + 1);
    const unused = mergeIds.filter((id) => !counts.has(id)).length;
    const rare = mergeIds.filter(
      (id) => (counts.get(id) ?? 0) > 0 && (counts.get(id) ?? 0) < 5,
    ).length;
    console.log(`\nOn ${values.file}:`);
    console.log(
      `  ${fmt(ids.length)} tokens, ${(bytes.length / ids.length).toFixed(2)} bytes/token`,
    );
    console.log(
      `  learned tokens never used: ${fmt(unused)}; used fewer than 5 times: ${fmt(rare)} (of ${fmt(mergeIds.length)})`,
    );
  }
}

class UsageError extends Error {}

function requireTok(path: string | undefined): string {
  if (!path) throw new UsageError('--tok <tokenizer.json> is required');
  return path;
}

function parseIntArg(value: string, name: string): number {
  const n = Number(value);
  if (!Number.isInteger(n)) throw new UsageError(`${name} must be an integer, got "${value}"`);
  return n;
}

async function readStdin(): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks).toString('utf8');
}

const commands: Record<string, (args: string[]) => Promise<void>> = {
  train,
  encode,
  decode,
  inspect,
};

async function main(): Promise<number> {
  const [command, ...rest] = process.argv.slice(2);
  const run = command ? commands[command] : undefined;
  if (!run) {
    console.error(USAGE);
    return command ? 1 : 0;
  }
  try {
    await run(rest);
    return 0;
  } catch (e) {
    console.error(`Error: ${(e as Error).message}`);
    if (e instanceof UsageError) console.error(`\n${USAGE}`);
    return 1;
  }
}

process.exitCode = await main();
