/**
 * Download a training corpus into data/raw/, verified against a pinned SHA-256.
 *
 *   pnpm data:fetch                     # tinyshakespeare (the default)
 *   pnpm data:fetch --name <dataset>
 *   pnpm data:fetch --list
 *   pnpm data:fetch --force             # replace a local file whose hash doesn't match
 */
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { join, relative } from 'node:path';
import { parseArgs } from 'node:util';

interface DatasetEntry {
  url: string;
  /** Expected SHA-256 of the file. `null` until it has been recorded from a first download. */
  sha256: string | null;
  source: string;
}

const DATASETS: Record<string, DatasetEntry> = {
  tinyshakespeare: {
    url: 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
    sha256: '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed',
    source: 'Tiny Shakespeare, from karpathy/char-rnn: ~1 MB of plays, public domain.',
  },
};

const ROOT = join(import.meta.dirname, '..');
const RAW_DIR = join(ROOT, 'data', 'raw');

const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');

function describe(bytes: Uint8Array): string {
  const text = new TextDecoder().decode(bytes);
  let chars = 0;
  for (const _ of text) chars++; // code points, not UTF-16 units
  const lines = text.split('\n').length - (text.endsWith('\n') ? 1 : 0);
  return `${bytes.length.toLocaleString('en')} bytes, ${chars.toLocaleString('en')} chars, ${lines.toLocaleString('en')} lines`;
}

/** Check a hash against the registry. Returns false only on a real mismatch. */
function checkHash(name: string, entry: DatasetEntry, actual: string): boolean {
  if (entry.sha256 === null) {
    console.warn(`  ! no pinned hash for "${name}" yet; record this in scripts/data-fetch.ts:`);
    console.warn(`    sha256: '${actual}'`);
    return true;
  }
  return actual === entry.sha256;
}

async function main(): Promise<number> {
  const { values } = parseArgs({
    options: {
      name: { type: 'string', default: 'tinyshakespeare' },
      force: { type: 'boolean', default: false },
      list: { type: 'boolean', default: false },
    },
  });

  if (values.list) {
    for (const [name, e] of Object.entries(DATASETS)) console.log(`${name.padEnd(18)} ${e.source}`);
    return 0;
  }

  const name = values.name;
  const entry = DATASETS[name];
  if (!entry) {
    console.error(`Unknown dataset "${name}". Available: ${Object.keys(DATASETS).join(', ')}`);
    return 1;
  }
  const target = join(RAW_DIR, `${name}.txt`);
  const shown = relative(ROOT, target);

  if (existsSync(target)) {
    const local = await readFile(target);
    const hash = sha256(local);
    if (checkHash(name, entry, hash)) {
      console.log(`${shown} already present, hash ok (${describe(local)})`);
      return 0;
    }
    if (!values.force) {
      console.error(`${shown} exists but its SHA-256 doesn't match the pinned one.`);
      console.error(`  expected ${entry.sha256}`);
      console.error(`  actual   ${hash}`);
      console.error('Run with --force to replace it with a fresh download.');
      return 1;
    }
    console.log(`${shown} has an unexpected hash; replacing it (--force).`);
  }

  console.log(`Downloading ${name} from ${entry.url}`);
  const res = await fetch(entry.url);
  if (!res.ok) {
    console.error(`Download failed: HTTP ${res.status} ${res.statusText}`);
    return 1;
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  const hash = sha256(bytes);
  if (!checkHash(name, entry, hash)) {
    // Never write unverified data: the source changed or the download is corrupt.
    console.error('Downloaded file does not match the pinned SHA-256; nothing was written.');
    console.error(`  expected ${entry.sha256}`);
    console.error(`  actual   ${hash}`);
    console.error('If the source changed on purpose, check the new file and update the registry.');
    return 1;
  }

  // Write to a temporary file and rename, so an interrupted run never leaves a partial file.
  await mkdir(RAW_DIR, { recursive: true });
  const tmp = `${target}.tmp-${process.pid}`;
  await writeFile(tmp, bytes);
  await rename(tmp, target);
  console.log(`Saved ${shown} (${describe(bytes)})`);
  console.log(`  sha256 ${hash}`);
  return 0;
}

process.exitCode = await main();
