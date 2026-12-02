/**
 * Running, recording and re-running experiments (issue 804, D-13).
 *
 * A runner computes results from a context (checkpoint, dataset) and a
 * configuration. The framework resolves and *verifies* the inputs, writes
 * the record, and can rerun a record from its manifest and compare the
 * results with the stored ones.
 */
import { existsSync } from 'node:fs';
import { readFile, rename } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import {
  type CheckpointRef,
  type DatasetRef,
  type Difference,
  diffResults,
  EXPERIMENT_FORMAT,
  EXPERIMENT_VERSION,
  type ExperimentManifest,
  isRoundingDifference,
  type Numerics,
  toJson,
  validateManifest,
} from '../../interp/experiment';
import { type CheckpointMeta, modelFromCheckpoint } from '../../io/checkpoint';
import type { GPT } from '../../model/gpt';
import { cpuBackend, getBackend, setBackend } from '../../tensor/backend';
import { createWasmBackend } from '../../tensor/wasm/backend';
import type { Tokenizer } from '../../tokenizer/tokenizer';
import { loadCheckpoint } from '../fs-checkpoint';
import { type LoadedDataset, loadDataset, sha256 } from '../fs-dataset';
import { writeFileAtomic } from '../fs-io';
import { createWorkerBackend } from '../matmul-workers';
import { buildManifest, NODE_ENVIRONMENT } from './manifest';

export interface ExperimentContext {
  root: string;
  log: (message: string) => void;
  /** Present when the runner needs a checkpoint. */
  checkpoint?: {
    dir: string;
    ref: CheckpointRef;
    model: GPT;
    tokenizer: Tokenizer | undefined;
    meta: CheckpointMeta;
  };
  /** Present when the runner needs a prepared dataset. */
  dataset?: { dir: string; ref: DatasetRef; data: LoadedDataset };
  /** Present when the runner needs a raw text file. */
  raw?: { path: string; ref: DatasetRef; bytes: Uint8Array };
  /** Inputs recorded with the run being repeated (for runners that verify more than one checkpoint). */
  expectedInputs?: Record<string, unknown>;
}

export interface RunOutput {
  results: unknown;
  /** Inputs to record beyond the checkpoint and dataset (verified on rerun). */
  inputs?: Record<string, unknown>;
  /** Further files of the record, e.g. a store or a figure. */
  files?: Record<string, string | Uint8Array>;
  report?: (manifest: ExperimentManifest) => string;
}

export interface Runner<C extends Record<string, unknown> = Record<string, unknown>> {
  name: string;
  description: string;
  needs: { checkpoint: boolean; dataset: 'prepared' | 'raw' | 'none' };
  defaultCheckpoint?: string;
  defaultData?: string;
  defaults: C;
  /** Result paths that legitimately vary between runs (timings, memory). */
  volatile: string[];
  /** Further files that must be byte-identical on rerun (when the record has them). */
  compareFiles?: string[];
  /** Use the worker-thread matmul backend (default: when the runner needs a checkpoint). */
  useWorkers?: boolean;
  run(ctx: ExperimentContext, config: C): Promise<RunOutput>;
  /** Turn a manifest written before issue 804 into the parts of the new format. */
  fromLegacy?(legacy: Record<string, unknown>): {
    config: C;
    checkpoint?: string;
    data?: string;
    inputs?: Record<string, unknown>;
  };
}

/** An input is missing or differs from the one a record was made with. */
export class InputError extends Error {
  override name = 'InputError';
}

const rel = (root: string, p: string) => relative(root, p) || '.';

/**
 * Load and verify a runner's inputs. With `expected` (a record being rerun),
 * the checkpoint's weights and the dataset must hash to the recorded values.
 */
export async function prepareContext(
  root: string,
  runner: Runner,
  options: {
    ckpt?: string;
    data?: string;
    expected?: ExperimentManifest;
    log?: (m: string) => void;
  } = {},
): Promise<ExperimentContext> {
  const { expected, log = (m) => console.log(m) } = options;
  const ctx: ExperimentContext = { root, log };
  if (expected?.inputs) ctx.expectedInputs = expected.inputs;

  if (runner.needs.checkpoint) {
    const path = options.ckpt ?? expected?.checkpoint?.path ?? runner.defaultCheckpoint;
    if (!path) throw new InputError(`${runner.name} needs a checkpoint: pass --ckpt <dir>`);
    const dir = resolve(root, path);
    if (!existsSync(join(dir, 'model.safetensors'))) {
      throw new InputError(
        `checkpoint ${rel(root, dir)} not found. Checkpoints are not in git: recreate it with the training run that produced it (see the run's runs/<run>/config.json) or pass --ckpt`,
      );
    }
    const modelSha256 = sha256(await readFile(join(dir, 'model.safetensors')));
    if (expected?.checkpoint && expected.checkpoint.modelSha256 !== modelSha256) {
      throw new InputError(
        `checkpoint ${rel(root, dir)} has changed since the record was made: model.safetensors hashes to ${modelSha256.slice(0, 12)}…, the record expects ${expected.checkpoint.modelSha256.slice(0, 12)}…`,
      );
    }
    const loaded = await loadCheckpoint(dir, { optimizer: false });
    ctx.checkpoint = {
      dir,
      ref: { path: rel(root, dir), step: loaded.meta.training?.step ?? null, modelSha256 },
      model: modelFromCheckpoint(loaded),
      tokenizer: loaded.tokenizer,
      meta: loaded.meta,
    };
  }

  if (runner.needs.dataset === 'prepared') {
    const path =
      options.data ??
      expected?.dataset?.dir ??
      ctx.checkpoint?.meta.data?.dir ??
      runner.defaultData;
    if (!path) throw new InputError(`${runner.name} needs a prepared dataset: pass --data <dir>`);
    const dir = resolve(root, path);
    if (!existsSync(join(dir, 'manifest.json'))) {
      throw new InputError(
        `dataset ${rel(root, dir)} not found. Datasets are not in git: recreate it with pnpm data:fetch and pnpm data:prep (same input and vocabulary), or pass --data`,
      );
    }
    let data: LoadedDataset;
    try {
      data = await loadDataset(dir);
    } catch (e) {
      throw new InputError(`dataset ${rel(root, dir)} is damaged: ${(e as Error).message}`);
    }
    if (expected?.dataset?.manifestHash && expected.dataset.manifestHash !== data.manifestHash) {
      throw new InputError(
        `dataset ${rel(root, dir)} differs from the one recorded: its manifest hashes to ${data.manifestHash.slice(0, 12)}…, the record expects ${expected.dataset.manifestHash.slice(0, 12)}…`,
      );
    }
    ctx.dataset = { dir, ref: { dir: rel(root, dir), manifestHash: data.manifestHash }, data };
  } else if (runner.needs.dataset === 'raw') {
    const path = options.data ?? expected?.dataset?.file ?? runner.defaultData;
    if (!path) throw new InputError(`${runner.name} needs a text file: pass --data <file>`);
    const file = resolve(root, path);
    if (!existsSync(file))
      throw new InputError(
        `${rel(root, file)} not found (data/ is not in git: pnpm data:fetch downloads it)`,
      );
    const bytes = new Uint8Array(await readFile(file));
    const hash = sha256(bytes);
    if (expected?.dataset?.sha256 && expected.dataset.sha256 !== hash) {
      throw new InputError(
        `${rel(root, file)} differs from the file recorded: SHA-256 ${hash.slice(0, 12)}…, the record expects ${expected.dataset.sha256.slice(0, 12)}…`,
      );
    }
    ctx.raw = { path: file, ref: { file: rel(root, file), sha256: hash }, bytes };
  }
  return ctx;
}

/**
 * Run with a fast backend when a model is involved: the worker threads for
 * 'cpu' numerics (bit-identical to one thread), the WebAssembly SIMD kernels
 * for 'wasm-simd' (issue 902).
 */
async function withBackend<T>(
  numerics: Numerics,
  useFast: boolean,
  fn: () => Promise<T>,
): Promise<T> {
  const previous = getBackend(); // restored afterwards, whatever it was
  if (numerics === 'wasm-simd') {
    setBackend(createWasmBackend());
    try {
      return await fn();
    } finally {
      setBackend(previous);
    }
  }
  if (!useFast) {
    // 'cpu' numerics: the CPU kernels, even if another backend is set.
    setBackend(cpuBackend);
    try {
      return await fn();
    } finally {
      setBackend(previous);
    }
  }
  const backend = await createWorkerBackend();
  setBackend(backend);
  try {
    return await fn();
  } finally {
    setBackend(previous);
    await backend.close();
  }
}

export async function runExperiment<C extends Record<string, unknown>>(
  root: string,
  runner: Runner<C>,
  ctx: ExperimentContext,
  config: C,
  command: string,
  numerics: Numerics = 'cpu',
): Promise<{ manifest: ExperimentManifest; output: RunOutput }> {
  const createdAt = new Date();
  const output = await withBackend(numerics, runner.useWorkers ?? runner.needs.checkpoint, () =>
    runner.run(ctx, config),
  );
  const manifest = buildManifest(root, {
    experiment: runner.name,
    createdAt,
    command,
    ...(ctx.checkpoint ? { checkpoint: ctx.checkpoint.ref } : {}),
    ...(ctx.dataset ? { dataset: ctx.dataset.ref } : ctx.raw ? { dataset: ctx.raw.ref } : {}),
    config,
    ...(output.inputs ? { inputs: output.inputs } : {}),
    environment: { ...NODE_ENVIRONMENT, backend: numerics },
  });
  return { manifest, output };
}

/** Write a record to experiments/<experiment>/<runId>/ and return its directory. */
export async function writeRecord(
  root: string,
  manifest: ExperimentManifest,
  output: RunOutput,
): Promise<string> {
  const dir = join(root, 'experiments', manifest.experiment, manifest.runId);
  await writeFileAtomic(join(dir, 'manifest.json'), toJson(manifest));
  await writeFileAtomic(join(dir, 'results.json'), toJson(output.results));
  for (const [name, content] of Object.entries(output.files ?? {}))
    await writeFileAtomic(join(dir, name), content);
  if (output.report) await writeFileAtomic(join(dir, 'report.md'), output.report(manifest));
  return dir;
}

export interface RerunOutcome {
  manifest: ExperimentManifest;
  differences: Difference[];
  /**
   * The record was computed by another JavaScript engine (e.g. in a browser)
   * and every difference is a number agreeing to 12 significant digits: the
   * engines round some Math functions differently. Counts as a match.
   */
  roundingOnly: boolean;
  /** The engine that made the record (if recorded) and the one that reran it. */
  engines: { recorded: string | null; rerun: string };
  /** Files compared byte for byte, and whether each matched. */
  files: { name: string; identical: boolean }[];
  output: RunOutput;
}

/** Re-execute a record from its manifest and compare the results (and listed files) with the stored ones. */
export async function rerunRecord(
  root: string,
  recordDir: string,
  registry: Record<string, Runner>,
  log?: (m: string) => void,
): Promise<RerunOutcome> {
  const manifest = validateManifest(
    JSON.parse(await readFile(join(recordDir, 'manifest.json'), 'utf8')),
  );
  const runner = registry[manifest.experiment];
  if (!runner) throw new InputError(`no runner for experiment "${manifest.experiment}"`);
  const ctx = await prepareContext(root, runner, { expected: manifest, ...(log ? { log } : {}) });
  const config = { ...runner.defaults, ...manifest.config };
  // Rerun with the numerics the record was made with (older records: 'cpu').
  const numerics = manifest.environment?.backend ?? 'cpu';
  const output = await withBackend(numerics, runner.useWorkers ?? runner.needs.checkpoint, () =>
    runner.run(ctx, config),
  );
  const stored = JSON.parse(await readFile(join(recordDir, 'results.json'), 'utf8')) as unknown;
  const differences = diffResults(stored, output.results, runner.volatile);
  if (manifest.inputs && output.inputs) {
    // Compare the inputs the record has (older records recorded fewer).
    const recorded = Object.fromEntries(
      Object.keys(manifest.inputs).map((k) => [k, output.inputs?.[k]]),
    );
    differences.push(
      ...diffResults(manifest.inputs, recorded).map((d) => ({ ...d, path: `inputs.${d.path}` })),
    );
  }
  const files = [];
  for (const name of runner.compareFiles ?? []) {
    const path = join(recordDir, name);
    const fresh = output.files?.[name];
    if (!existsSync(path) || fresh === undefined) continue;
    const bytes = typeof fresh === 'string' ? new TextEncoder().encode(fresh) : fresh;
    files.push({ name, identical: sha256(await readFile(path)) === sha256(bytes) });
  }
  const recorded = manifest.environment?.engine ?? null;
  const otherEngine = recorded !== null && recorded !== NODE_ENVIRONMENT.engine;
  const roundingOnly =
    otherEngine && differences.length > 0 && differences.every(isRoundingDifference);
  return {
    manifest,
    differences,
    roundingOnly,
    engines: { recorded, rerun: NODE_ENVIRONMENT.engine },
    files,
    output,
  };
}

/**
 * Convert a record written before issue 804 into the new manifest format,
 * keeping the old manifest under `legacy`. Records already in the new
 * format are left alone.
 */
export async function migrateRecord(
  root: string,
  recordDir: string,
  registry: Record<string, Runner>,
): Promise<'migrated' | 'already current'> {
  const path = join(recordDir, 'manifest.json');
  const legacy = JSON.parse(await readFile(path, 'utf8')) as Record<string, unknown>;
  if (legacy.format === EXPERIMENT_FORMAT) return 'already current';
  const name = String(legacy.experiment);
  const runner = registry[name];
  if (!runner?.fromLegacy) throw new InputError(`don't know how to migrate a "${name}" record`);
  const parts = runner.fromLegacy(legacy);
  let checkpoint: CheckpointRef | undefined;
  if (parts.checkpoint) {
    const dir = resolve(root, parts.checkpoint);
    const meta = existsSync(join(dir, 'meta.json'))
      ? (JSON.parse(await readFile(join(dir, 'meta.json'), 'utf8')) as CheckpointMeta)
      : null;
    const recorded = typeof legacy.modelSha256 === 'string' ? legacy.modelSha256 : null;
    const modelSha256 =
      recorded ??
      (existsSync(join(dir, 'model.safetensors'))
        ? sha256(await readFile(join(dir, 'model.safetensors')))
        : '');
    checkpoint = { path: rel(root, dir), step: meta?.training?.step ?? null, modelSha256 };
  }
  const legacyData = (legacy.data ?? legacy.dataset) as Record<string, unknown> | undefined;
  const dataset: DatasetRef | undefined = legacyData
    ? {
        ...(typeof legacyData.dir === 'string' ? { dir: legacyData.dir } : {}),
        ...(typeof legacyData.manifestHash === 'string'
          ? { manifestHash: legacyData.manifestHash }
          : {}),
        ...(typeof legacyData.file === 'string' ? { file: legacyData.file } : {}),
        ...(typeof legacyData.sha256 === 'string' ? { sha256: legacyData.sha256 } : {}),
      }
    : undefined;
  const manifest: ExperimentManifest = {
    format: EXPERIMENT_FORMAT,
    version: EXPERIMENT_VERSION,
    experiment: name,
    runId: String(legacy.runId),
    createdAt: String(legacy.createdAt),
    git: (legacy.git as ExperimentManifest['git']) ?? { sha: null, dirty: false },
    command: String(legacy.command ?? `(before issue 804) ${name}`),
    ...(checkpoint ? { checkpoint } : {}),
    ...(dataset ? { dataset } : {}),
    config: parts.config,
    ...(parts.inputs ? { inputs: parts.inputs } : {}),
    legacy,
  };
  // Records whose results lived in another file.
  if (!existsSync(join(recordDir, 'results.json')) && existsSync(join(recordDir, 'summary.json'))) {
    await rename(join(recordDir, 'summary.json'), join(recordDir, 'results.json'));
  }
  await writeFileAtomic(path, toJson(manifest));
  return 'migrated';
}
