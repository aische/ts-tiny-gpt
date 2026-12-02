/**
 * The Gutenberg corpus (issue 903): public-domain books listed in
 * scripts/corpus/gutenberg.json.
 *
 *   pnpm corpus fetch [--pin]   download missing books into data/raw/gutenberg/ (2 s apart,
 *                               from gutenberg.pglaf.org, else gutenberg.org),
 *                               check each file's title and its pinned SHA-256;
 *                               --pin records the hashes of books that have none yet
 *   pnpm corpus build           strip Project Gutenberg's header and licence footer, and
 *                               write data/raw/gutenberg-corpus.txt (books separated by
 *                               SEPARATOR, validation books last) and a JSON summary
 *
 * Then: pnpm data:prep --input data/raw/gutenberg-corpus.txt --vocab 4000
 *         --doc-separator '<|endofbook|>' --val-docs <the number of validation books>
 */
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

export const SEPARATOR = '<|endofbook|>';
const ROOT = join(import.meta.dirname, '..');
const REGISTRY = join(ROOT, 'scripts/corpus/gutenberg.json');
const RAW = join(ROOT, 'data/raw/gutenberg');
const OUT = join(ROOT, 'data/raw/gutenberg-corpus.txt');

interface Book {
  id: number;
  title: string;
  author: string;
  genre: string;
  split: 'train' | 'val';
  sha256: string | null;
}

/**
 * Where the files come from: the Project Gutenberg Literary Archive Foundation's
 * own mirror first (gutenberg.org asks automated clients to prefer mirrors), then
 * gutenberg.org. Both serve the same files; the pinned hashes check that.
 */
const HOSTS = ['https://gutenberg.pglaf.org', 'https://www.gutenberg.org'];

const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const norm = (s: string) =>
  s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** The "Title:" line of a Project Gutenberg file. */
export function headerTitle(text: string): string | null {
  return /^Title:\s*(.+)$/m.exec(text.slice(0, 5000))?.[1]?.trim() ?? null;
}

/** The book between "*** START OF … ***" and "*** END OF … ***". */
export function stripGutenberg(text: string): string {
  const start = /\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG E-?BOOK[^*]*\*\*\*/i.exec(text);
  const end = /\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG E-?BOOK/i.exec(text);
  if (!start || !end || end.index < start.index)
    throw new Error('Project Gutenberg start/end markers not found');
  return text.slice(start.index + start[0].length, end.index).trim();
}

async function fetchBooks(pin: boolean) {
  const registry = JSON.parse(await readFile(REGISTRY, 'utf8')) as { books: Book[] };
  await mkdir(RAW, { recursive: true });
  let failures = 0;
  for (const book of registry.books) {
    const file = join(RAW, `${book.id}.txt`);
    let bytes: Uint8Array;
    if (existsSync(file)) bytes = new Uint8Array(await readFile(file));
    else {
      let response: Response | null = null;
      for (const host of HOSTS) {
        response = await fetch(`${host}/cache/epub/${book.id}/pg${book.id}.txt`, {
          headers: { 'User-Agent': 'tiny-gpt-corpus-fetch' },
        });
        if (response.ok) break;
        await wait(2000);
      }
      if (!response?.ok) {
        console.error(`✗ ${book.id} ${book.title}: HTTP ${response?.status}`);
        failures++;
        continue;
      }
      bytes = new Uint8Array(await response.arrayBuffer());
      await wait(2000); // be polite to gutenberg.org
    }
    const text = new TextDecoder().decode(bytes);
    const title = headerTitle(text);
    if (!title || !norm(title).startsWith(norm(book.title))) {
      console.error(`✗ ${book.id}: expected "${book.title}", the file says "${title}"`);
      failures++;
      continue;
    }
    const hash = sha256(bytes);
    if (book.sha256 && book.sha256 !== hash) {
      console.error(
        `✗ ${book.id} ${book.title}: SHA-256 ${hash.slice(0, 12)}… ≠ pinned ${book.sha256.slice(0, 12)}…`,
      );
      failures++;
      continue;
    }
    if (!existsSync(file)) await writeFile(file, bytes);
    if (!book.sha256 && pin) book.sha256 = hash;
    console.log(
      `✓ ${String(book.id).padStart(5)} ${book.title} (${(bytes.length / 1024).toFixed(0)} KB)`,
    );
  }
  if (pin) await writeFile(REGISTRY, `${JSON.stringify(registry, null, 2)}\n`);
  if (failures) {
    console.error(`${failures} book(s) failed`);
    process.exitCode = 1;
  }
}

async function build() {
  const registry = JSON.parse(await readFile(REGISTRY, 'utf8')) as { books: Book[] };
  const ordered = [
    ...registry.books.filter((b) => b.split === 'train'),
    ...registry.books.filter((b) => b.split === 'val'),
  ];
  const texts: string[] = [];
  const summary = [];
  for (const book of ordered) {
    const bytes = new Uint8Array(await readFile(join(RAW, `${book.id}.txt`)));
    if (book.sha256 && sha256(bytes) !== book.sha256)
      throw new Error(`${book.id}: file differs from the pinned hash; run pnpm corpus fetch`);
    const text = stripGutenberg(new TextDecoder().decode(bytes));
    if (text.includes(SEPARATOR)) throw new Error(`${book.id} contains the separator`);
    texts.push(text);
    summary.push({ ...book, chars: text.length });
  }
  const corpus = texts.join(SEPARATOR);
  await writeFile(OUT, corpus);
  const valChars = summary.filter((b) => b.split === 'val').reduce((n, b) => n + b.chars, 0);
  const total = summary.reduce((n, b) => n + b.chars, 0);
  const valBooks = summary.filter((b) => b.split === 'val').length;
  await writeFile(
    OUT.replace(/\.txt$/, '.json'),
    `${JSON.stringify({ separator: SEPARATOR, valBooks, books: summary }, null, 2)}\n`,
  );
  console.log(
    `wrote ${OUT}: ${ordered.length} books, ${total.toLocaleString('en')} characters (validation ${valBooks} books, ${((100 * valChars) / total).toFixed(2)}%)`,
  );
  console.log(
    `next: pnpm data:prep --input data/raw/gutenberg-corpus.txt --vocab 4000 --doc-separator '${SEPARATOR}' --val-docs ${valBooks}`,
  );
}

if (import.meta.main) {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: { pin: { type: 'boolean', default: false } },
  });
  if (positionals[0] === 'fetch') await fetchBooks(values.pin);
  else if (positionals[0] === 'build') await build();
  else {
    console.error('Usage: pnpm corpus fetch [--pin] | pnpm corpus build');
    process.exitCode = 1;
  }
}
