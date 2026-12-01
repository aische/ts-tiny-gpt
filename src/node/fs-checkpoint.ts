/**
 * Checkpoint directories on disk (issue 504):
 *
 *   checkpoints/<run>/
 *     step-000500/   meta.json, model.safetensors, optimizer.safetensors, tokenizer.json
 *     step-001000/
 *     latest         "step-001000": the newest complete checkpoint
 *
 * A checkpoint is written into a hidden temporary directory and renamed into
 * place only once every file is complete; `latest` is updated (atomically)
 * after that. A crash or kill mid-write leaves at most a stray temporary
 * directory, which the next save removes, and `latest` keeps pointing at the
 * previous complete checkpoint.
 */
import { existsSync } from 'node:fs';
import { mkdir, readdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { CHECKPOINT_FILES, type DecodedCheckpoint, decodeCheckpoint } from '../io/checkpoint';
import { writeFileAtomic } from './fs-io';

export const LATEST = 'latest';
const TMP_PREFIX = '.tmp-';

export const checkpointName = (step: number) => `step-${String(step).padStart(6, '0')}`;

export interface SaveCheckpointOptions {
  /** Keep only the newest N checkpoints of this run (0 = keep all). */
  keepLast?: number;
}

/**
 * Write a checkpoint's files to `<runDir>/step-NNNNNN/` and point `latest` at
 * it. Replaces an existing checkpoint of the same step. Returns its directory.
 */
export async function saveCheckpoint(
  runDir: string,
  step: number,
  files: Partial<Record<string, string | Uint8Array>>,
  options: SaveCheckpointOptions = {},
): Promise<string> {
  const name = checkpointName(step);
  const dir = join(runDir, name);
  await mkdir(runDir, { recursive: true });
  await removeStrayTemporaries(runDir);

  const tmp = join(runDir, `${TMP_PREFIX}${name}-${process.pid}-${Date.now()}`);
  await mkdir(tmp);
  try {
    // meta.json last: a directory with meta.json has all its other files.
    const entries = Object.entries(files).sort(([a], [b]) =>
      a === CHECKPOINT_FILES.meta ? 1 : b === CHECKPOINT_FILES.meta ? -1 : 0,
    );
    for (const [file, data] of entries) {
      if (data !== undefined) await writeFile(join(tmp, file), data);
    }
    if (existsSync(dir)) {
      const old = join(runDir, `${TMP_PREFIX}old-${name}-${process.pid}-${Date.now()}`);
      await rename(dir, old);
      await rename(tmp, dir);
      await rm(old, { recursive: true, force: true });
    } else {
      await rename(tmp, dir);
    }
  } catch (e) {
    await rm(tmp, { recursive: true, force: true });
    throw e;
  }
  await writeFileAtomic(join(runDir, LATEST), `${name}\n`);

  const keepLast = options.keepLast ?? 0;
  if (keepLast > 0) {
    const all = await listCheckpoints(runDir);
    for (const old of all.slice(0, Math.max(0, all.length - keepLast))) {
      if (old !== name) await rm(join(runDir, old), { recursive: true, force: true });
    }
  }
  return dir;
}

/** Complete checkpoints of a run, oldest first. */
export async function listCheckpoints(runDir: string): Promise<string[]> {
  if (!existsSync(runDir)) return [];
  const names = (await readdir(runDir)).filter((n) => /^step-\d+$/.test(n));
  const complete = [];
  for (const n of names.sort()) {
    if (existsSync(join(runDir, n, CHECKPOINT_FILES.meta))) complete.push(n);
  }
  return complete;
}

/**
 * Find a checkpoint directory: `path` itself if it holds a meta.json, or the
 * checkpoint its `latest` file names (for a run directory like checkpoints/<run>).
 */
export async function resolveCheckpoint(path: string): Promise<string> {
  if (existsSync(join(path, CHECKPOINT_FILES.meta))) return path;
  const latest = join(path, LATEST);
  if (existsSync(latest)) {
    const dir = join(path, (await readFile(latest, 'utf8')).trim());
    if (existsSync(join(dir, CHECKPOINT_FILES.meta))) return dir;
    throw new Error(`${latest} names ${dir}, which is not a complete checkpoint`);
  }
  const exists = existsSync(path) && (await stat(path)).isDirectory();
  throw new Error(
    exists
      ? `${path} is neither a checkpoint (no ${CHECKPOINT_FILES.meta}) nor a run directory (no ${LATEST})`
      : `${path} does not exist`,
  );
}

export interface LoadCheckpointOptions {
  /** Read optimizer.safetensors (needed to resume training). Default true. */
  optimizer?: boolean;
}

/** Load a checkpoint directory, or the latest checkpoint of a run directory. */
export async function loadCheckpoint(
  path: string,
  options: LoadCheckpointOptions = {},
): Promise<DecodedCheckpoint & { dir: string }> {
  const dir = await resolveCheckpoint(path);
  const optional = async <T>(file: string, read: (p: string) => Promise<T>) =>
    existsSync(join(dir, file)) ? read(join(dir, file)) : undefined;
  const files: Parameters<typeof decodeCheckpoint>[0] = {
    'meta.json': await readFile(join(dir, CHECKPOINT_FILES.meta), 'utf8'),
    'model.safetensors': await readFile(join(dir, CHECKPOINT_FILES.model)),
    'tokenizer.json': await optional(CHECKPOINT_FILES.tokenizer, (p) => readFile(p, 'utf8')),
  };
  if (options.optimizer ?? true) {
    files['optimizer.safetensors'] = await optional(CHECKPOINT_FILES.optimizer, (p) => readFile(p));
  }
  return { ...decodeCheckpoint(files), dir };
}

async function removeStrayTemporaries(runDir: string): Promise<void> {
  for (const n of await readdir(runDir)) {
    if (n.startsWith(TMP_PREFIX)) await rm(join(runDir, n), { recursive: true, force: true });
  }
}
