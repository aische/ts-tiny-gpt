/**
 * The lab server (D-12, issue 702): HTTP endpoints over the
 * project's checkpoints/, runs/ and experiments/, served by the Vite dev and
 * preview servers. Training stays a CLI process; the UI only reads, except
 * that it can save an Experiment Lab result as a new record.
 *
 *   GET /api/checkpoints                              runs with their checkpoints (from meta.json)
 *   GET /api/checkpoints/<run>/<checkpoint>/<file>    meta.json | model.safetensors | tokenizer.json
 *   GET /api/runs                                     runs with their config.json
 *   GET /api/runs/<run>/<file>                        config.json | metrics.jsonl
 *                                                     (?from=<byte> returns only what was appended after that
 *                                                     offset, so a dashboard can follow a running training)
 *   GET /api/experiments                              experiment records and their files
 *   GET /api/experiments/<experiment>/<run-id>/<file>
 *   GET /api/data/<dataset>/<file>                    a prepared dataset's manifest.json | tokenizer.json |
 *                                                     train.bin | val.bin (token ids, e.g. for neuron contexts)
 *
 *
 * One write (issue 805, D-12):
 *
 *   POST /api/experiments                             save an Experiment Lab result as a record
 *                                                     ({ experiment, checkpoint, config, results });
 *                                                     only lab-* experiments, never overwriting, at
 *                                                     most 4 MB; the server fills in hashes and git info
 *
 * Every path segment must be a plain name (letters, digits, ".", "_", "-",
 * not starting with "."), so requests can't escape the three folders.
 */
import { existsSync } from 'node:fs';
import { open, readdir, readFile, stat } from 'node:fs/promises';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { join } from 'node:path';
import type { Plugin } from 'vite';
import { SaveError, type SaveRequest, saveLabRecord } from '../src/node/experiments/lab';

export interface LabRoots {
  checkpoints: string;
  runs: string;
  experiments: string;
  /** Prepared datasets (data/prepared). */
  data: string;
  /** The project root, which records refer to checkpoints and data from; saving needs it. */
  project?: string;
}

export const MAX_SAVE_BYTES = 4 * 1024 * 1024;

export interface LabResponse {
  status: number;
  contentType: string;
  body: string | Uint8Array;
}

const NAME = /^[A-Za-z0-9_-][A-Za-z0-9._-]*$/;
const CHECKPOINT_FILES = new Set(['meta.json', 'model.safetensors', 'tokenizer.json']);
const RUN_FILES = new Set(['config.json', 'metrics.jsonl']);
const DATA_FILES = new Set(['manifest.json', 'tokenizer.json', 'train.bin', 'val.bin']);
const TYPES: Record<string, string> = {
  '.json': 'application/json',
  '.jsonl': 'application/x-ndjson',
  '.md': 'text/markdown; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.safetensors': 'application/octet-stream',
  '.bin': 'application/octet-stream',
};

const json = (value: unknown, status = 200): LabResponse => ({
  status,
  contentType: 'application/json',
  body: JSON.stringify(value),
});
const notFound = (what: string) => json({ error: `not found: ${what}` }, 404);

async function dirs(path: string): Promise<string[]> {
  if (!existsSync(path)) return [];
  const names = await readdir(path, { withFileTypes: true });
  return names
    .filter((d) => d.isDirectory() && NAME.test(d.name))
    .map((d) => d.name)
    .sort();
}

/** A file, or with `from` only its bytes from that offset on. */
async function file(path: string, from = 0): Promise<LabResponse> {
  if (!existsSync(path) || !(await stat(path)).isFile())
    return notFound(path.split('/').slice(-3).join('/'));
  const ext = path.slice(path.lastIndexOf('.'));
  const type = TYPES[ext] ?? 'application/octet-stream';
  if (from === 0)
    return { status: 200, contentType: type, body: new Uint8Array(await readFile(path)) };
  const handle = await open(path, 'r');
  try {
    const { size } = await handle.stat();
    const body = new Uint8Array(Math.max(0, size - from));
    if (body.length > 0) await handle.read(body, 0, body.length, from);
    return { status: 200, contentType: type, body };
  } finally {
    await handle.close();
  }
}

async function readJson(path: string): Promise<unknown> {
  try {
    return JSON.parse(await readFile(path, 'utf8'));
  } catch {
    return null;
  }
}

/** Summaries of every run's complete checkpoints, oldest first. */
async function listCheckpoints(root: string) {
  const runs = [];
  for (const run of await dirs(root)) {
    const checkpoints = [];
    for (const name of await dirs(join(root, run))) {
      // biome-ignore lint/suspicious/noExplicitAny: meta.json is checked field by field below
      const meta = (await readJson(join(root, run, name, 'meta.json'))) as any;
      if (meta?.format !== 'tinygpt-checkpoint') continue;
      checkpoints.push({
        name,
        path: `${run}/${name}`,
        step: meta.training?.step ?? null,
        valLoss: meta.training?.lastEval?.valLoss ?? null,
        valStep: meta.training?.lastEval?.step ?? null,
        params: meta.model?.params ?? null,
        bytes:
          (await stat(join(root, run, name, 'model.safetensors')).catch(() => null))?.size ?? null,
        createdAt: meta.createdAt ?? null,
      });
    }
    if (checkpoints.length === 0) continue;
    const latest = existsSync(join(root, run, 'latest'))
      ? (await readFile(join(root, run, 'latest'), 'utf8')).trim()
      : null;
    runs.push({ run, latest, checkpoints });
  }
  return runs;
}

/** Answer one lab API request, or null if the path isn't an API path. */
export async function handleLabRequest(
  pathname: string,
  roots: LabRoots,
  search: URLSearchParams = new URLSearchParams(),
): Promise<LabResponse | null> {
  if (!pathname.startsWith('/api/')) return null;
  const parts = pathname.slice('/api/'.length).split('/').filter(Boolean).map(decodeURIComponent);
  if (parts.slice(1).some((p) => !NAME.test(p))) return json({ error: 'invalid path' }, 400);
  const [area, ...rest] = parts;

  if (area === 'checkpoints') {
    if (rest.length === 0) return json(await listCheckpoints(roots.checkpoints));
    const [run, ckpt, name] = rest;
    if (rest.length === 3 && CHECKPOINT_FILES.has(name as string)) {
      return file(join(roots.checkpoints, run as string, ckpt as string, name as string));
    }
  } else if (area === 'runs') {
    if (rest.length === 0) {
      const runs = [];
      for (const run of await dirs(roots.runs)) {
        const metrics = await stat(join(roots.runs, run, 'metrics.jsonl')).catch(() => null);
        runs.push({
          run,
          config: await readJson(join(roots.runs, run, 'config.json')),
          hasMetrics: metrics !== null,
          metricsBytes: metrics?.size ?? 0,
          /** Last write, to tell a run in progress from a finished one. */
          metricsModifiedMs: metrics?.mtimeMs ?? null,
        });
      }
      return json(runs);
    }
    const [run, name] = rest;
    if (rest.length === 2 && RUN_FILES.has(name as string)) {
      const from = Number(search.get('from') ?? 0);
      if (!(Number.isInteger(from) && from >= 0))
        return json({ error: 'from must be a byte offset' }, 400);
      return file(join(roots.runs, run as string, name as string), from);
    }
  } else if (area === 'experiments') {
    if (rest.length === 0) {
      const records = [];
      for (const experiment of await dirs(roots.experiments)) {
        for (const runId of await dirs(join(roots.experiments, experiment))) {
          const files = (await readdir(join(roots.experiments, experiment, runId)))
            .filter((f) => NAME.test(f))
            .sort();
          records.push({ experiment, runId, files });
        }
      }
      return json(records);
    }
    if (rest.length === 3)
      return file(join(roots.experiments, ...(rest as [string, string, string])));
  } else if (area === 'data') {
    const [dataset, name] = rest;
    if (rest.length === 2 && DATA_FILES.has(name as string)) {
      return file(join(roots.data, dataset as string, name as string));
    }
  }
  return notFound(pathname);
}

/** Save an Experiment Lab result (the POST body, as JSON text) as a record. */
export async function handleLabSave(
  body: string,
  roots: LabRoots,
  userAgent = '',
): Promise<LabResponse> {
  if (!roots.project) return json({ error: 'saving is not enabled' }, 405);
  if (body.length > MAX_SAVE_BYTES) return json({ error: 'too large' }, 413);
  let request: SaveRequest;
  try {
    request = JSON.parse(body) as SaveRequest;
  } catch {
    return json({ error: 'body is not JSON' }, 400);
  }
  if (!request || typeof request !== 'object') return json({ error: 'body is not an object' }, 400);
  try {
    const dir = await saveLabRecord(roots.project, request, { userAgent });
    return json({ dir, rerun: `pnpm exp rerun ${dir}` }, 201);
  } catch (e) {
    if (e instanceof SaveError) return json({ error: e.message }, e.status);
    throw e;
  }
}

async function readBody(req: IncomingMessage): Promise<string | null> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of req) {
    size += (chunk as Buffer).length;
    if (size > MAX_SAVE_BYTES) return null;
    chunks.push(chunk as Buffer);
  }
  return Buffer.concat(chunks).toString('utf8');
}

/** Vite plugin serving the lab API from both the dev and the preview server. */
export function labServer(roots: LabRoots): Plugin {
  const middleware = async (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const url = new URL(req.url ?? '/', 'http://lab');
    const pathname = url.pathname;
    if (!pathname.startsWith('/api/')) return next();
    const save = req.method === 'POST' && pathname === '/api/experiments';
    if (req.method !== 'GET' && req.method !== 'HEAD' && !save) {
      res.writeHead(405, { 'Content-Type': 'application/json' }).end('{"error":"read-only"}');
      return;
    }
    try {
      let response: LabResponse;
      if (save) {
        const body = await readBody(req);
        response =
          body === null
            ? json({ error: 'too large' }, 413)
            : await handleLabSave(body, roots, req.headers['user-agent']);
      } else response = (await handleLabRequest(pathname, roots, url.searchParams)) as LabResponse;
      res.writeHead(response.status, {
        'Content-Type': response.contentType,
        'Cache-Control': 'no-store',
      });
      res.end(req.method === 'HEAD' ? undefined : response.body);
    } catch (e) {
      res
        .writeHead(500, { 'Content-Type': 'application/json' })
        .end(JSON.stringify({ error: String(e) }));
    }
  };
  return {
    name: 'tinygpt-lab-server',
    configureServer: (server) => {
      server.middlewares.use(middleware);
    },
    configurePreviewServer: (server) => {
      server.middlewares.use(middleware);
    },
  };
}
