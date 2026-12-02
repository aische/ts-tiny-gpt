/**
 * Experiment records (spec §10, D-13, issue 804). Every run writes
 * `experiments/<experiment>/<run-id>/manifest.json` (what was run, on which
 * checkpoint and data, with which configuration and code version) and
 * `results.json` (what came out), so it can be rerun and checked.
 *
 * Pure: the format, validation and comparison of results. Running, loading
 * checkpoints and writing files live in src/node/experiments/.
 */

export const EXPERIMENT_FORMAT = 'tinygpt-experiment';
export const EXPERIMENT_VERSION = 1;

export interface CheckpointRef {
  /** Relative to the project root, e.g. "checkpoints/shakespeare-baseline/step-002250". */
  path: string;
  step: number | null;
  modelSha256: string;
}

export interface DatasetRef {
  /** A prepared dataset (data/prepared/<name>): its directory and manifest hash… */
  dir?: string;
  manifestHash?: string;
  /** …or a raw text file and its SHA-256. */
  file?: string;
  sha256?: string;
}

export interface ExperimentManifest {
  format: typeof EXPERIMENT_FORMAT;
  version: number;
  experiment: string;
  runId: string;
  createdAt: string;
  git: { sha: string | null; dirty: boolean };
  /** The command that produced the record. */
  command: string;
  checkpoint?: CheckpointRef;
  dataset?: DatasetRef;
  /** Everything the runner needs to reproduce the results (seeds included). */
  config: Record<string, unknown>;
  /** Further inputs a runner checks itself (e.g. several checkpoints). */
  inputs?: Record<string, unknown>;
  /** The manifest as first written, for records migrated from an older format. */
  legacy?: unknown;
  /** Where the results were computed (records from issue 805 on). */
  environment?: Environment;
}

/**
 * The JavaScript engine that computed a record's results. Engines may round
 * Math.exp (and other functions ECMAScript leaves implementation-defined)
 * differently in the last bit, so a record computed in a browser can differ
 * from a Node rerun by that much (issue 805).
 */
export interface Environment {
  runtime: 'node' | 'browser';
  /** e.g. "Node 24.22.1 (V8 13.6.233.17-node.58)" or "Chrome 158". */
  engine: string;
  /**
   * The matmul numerics (issue 902): 'cpu' for the CPU kernels and the worker
   * threads (bit-identical), 'wasm-simd' for the WebAssembly SIMD kernels.
   * Absent in older records, which all used 'cpu'.
   */
  backend?: Numerics;
}

/** Matmul numerics: backends within one class give bit-identical results. */
export type Numerics = 'cpu' | 'wasm-simd';
export const NUMERICS: readonly Numerics[] = ['cpu', 'wasm-simd'];

/** The browser and its major version from a User-Agent header, e.g. "Chrome 158". */
export function browserEngine(userAgent: string): string {
  for (const [name, re] of [
    ['Edge', /Edg\/(\d+)/],
    ['Chrome', /Chrome\/(\d+)/],
    ['Firefox', /Firefox\/(\d+)/],
    ['Safari', /Version\/(\d+)[^ ]* Safari\//],
  ] as const) {
    const m = re.exec(userAgent);
    if (m) return `${name} ${m[1]}`;
  }
  return userAgent.slice(0, 120) || 'unknown browser';
}

/** Two finite numbers that agree to 12 significant digits: a difference only in rounding. */
export function isRoundingDifference(d: Difference): boolean {
  const { expected: a, actual: b } = d;
  if (typeof a !== 'number' || typeof b !== 'number') return false;
  if (!(Number.isFinite(a) && Number.isFinite(b))) return false;
  return Math.abs(a - b) <= 1e-12 * Math.max(Math.abs(a), Math.abs(b));
}

/** A sortable, file-name-safe id from a date: 2026-12-01T18-18-29. */
export function runIdFor(date: Date): string {
  return date.toISOString().slice(0, 19).replace(/:/g, '-');
}

export class ManifestError extends Error {
  override name = 'ManifestError';
}

export function validateManifest(value: unknown): ExperimentManifest {
  const m = value as Partial<ExperimentManifest> | null;
  if (!m || typeof m !== 'object') throw new ManifestError('manifest.json is not an object');
  if (m.format !== EXPERIMENT_FORMAT) {
    throw new ManifestError(
      `manifest.json is not a ${EXPERIMENT_FORMAT} record (format ${JSON.stringify(m.format)}); an older record may need \`pnpm exp migrate\``,
    );
  }
  if (m.version !== EXPERIMENT_VERSION)
    throw new ManifestError(`manifest.json version ${m.version} is not supported`);
  for (const key of ['experiment', 'runId', 'createdAt', 'command'] as const) {
    if (typeof m[key] !== 'string') throw new ManifestError(`manifest.json: "${key}" is missing`);
  }
  if (!m.config || typeof m.config !== 'object')
    throw new ManifestError('manifest.json: "config" is missing');
  if (
    m.checkpoint &&
    (typeof m.checkpoint.path !== 'string' || typeof m.checkpoint.modelSha256 !== 'string')
  ) {
    throw new ManifestError('manifest.json: "checkpoint" needs a path and modelSha256');
  }
  return m as ExperimentManifest;
}

/** JSON as written to results.json (Infinity as "Infinity", undefined dropped). */
export function toJson(value: unknown): string {
  return `${JSON.stringify(value, (_, v) => (v === Number.POSITIVE_INFINITY ? 'Infinity' : v), 2)}\n`;
}

export interface Difference {
  path: string;
  expected: unknown;
  actual: unknown;
}

/** Whether a dotted path matches a pattern where "*" stands for one segment. */
function matches(path: string[], pattern: string[]): boolean {
  return path.length === pattern.length && pattern.every((p, i) => p === '*' || p === path[i]);
}

/**
 * Differences between two results (as stored in JSON). Numbers must be
 * exactly equal: the experiments are deterministic. `ignore` lists paths of
 * values expected to vary between runs, such as timings ("seconds",
 * "rows.*.trainSeconds"). At most `limit` differences are returned.
 */
export function diffResults(
  expected: unknown,
  actual: unknown,
  ignore: string[] = [],
  limit = 50,
): Difference[] {
  const patterns = ignore.map((p) => p.split('.'));
  const out: Difference[] = [];
  const normalized = JSON.parse(toJson(actual)) as unknown;
  const walk = (a: unknown, b: unknown, path: string[]) => {
    if (out.length >= limit) return;
    if (patterns.some((p) => matches(path, p))) return;
    const isObj = (x: unknown) => typeof x === 'object' && x !== null;
    if (Array.isArray(a) && Array.isArray(b)) {
      if (a.length !== b.length)
        out.push({ path: `${path.join('.')} (length)`, expected: a.length, actual: b.length });
      for (let i = 0; i < Math.min(a.length, b.length); i++) walk(a[i], b[i], [...path, String(i)]);
      return;
    }
    if (isObj(a) && isObj(b) && !Array.isArray(a) && !Array.isArray(b)) {
      const keys = new Set([...Object.keys(a as object), ...Object.keys(b as object)]);
      for (const k of keys)
        walk((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k], [...path, k]);
      return;
    }
    const same =
      a === b ||
      (typeof a === 'number' && typeof b === 'number' && Number.isNaN(a) && Number.isNaN(b));
    if (!same) out.push({ path: path.join('.') || '(root)', expected: a, actual: b });
  };
  walk(expected, normalized, []);
  return out;
}
