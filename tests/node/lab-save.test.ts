import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { toJson } from '../../src/interp/experiment';
import {
  type AblationProbeConfig,
  ablationProbe,
  type SteeringProbeConfig,
  steeringProbe,
} from '../../src/interp/lab';
import { encodeCheckpoint } from '../../src/io/checkpoint';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { rerunRecord } from '../../src/node/experiments/framework';
import { SaveError, saveLabRecord } from '../../src/node/experiments/lab';
import { REGISTRY } from '../../src/node/experiments/registry';
import { saveCheckpoint } from '../../src/node/fs-checkpoint';
import { loadDataset, writePreparedDataset } from '../../src/node/fs-dataset';
import { getBackend } from '../../src/tensor/backend';
import { prepareDataset } from '../../src/training/dataset';
import { handleLabSave, type LabRoots, MAX_SAVE_BYTES } from '../../web/lab-server';

/** The numerics the results below are computed with (the whole suite may run on wasm, 902). */
const backend = getBackend().name === 'wasm-simd' ? 'wasm-simd' : 'cpu';

let root: string;
let model: GPT;
let val: Uint16Array;
let steeringResults: unknown;
const text =
  'Now is the winter of our discontent made glorious summer by this sun of York. '.repeat(30);
const clean = { normalizeNewlines: true, stripControl: true, nfc: true, collapseBlankLines: true };
const generation = { maxNewTokens: 6, temperature: 0.8, topK: 20, seed: 2 };
const ablation: AblationProbeConfig = {
  prompt: 'Now is the winter',
  layer: 1,
  component: 'neurons',
  indices: [3],
  mode: 'mean',
  targets: [],
  generation,
  meanBatches: 1,
};
const steering: SteeringProbeConfig = {
  layer: 0,
  groupA: ['glorious summer'],
  groupB: ['winter of our discontent'],
  scale: 3,
  prompt: 'Now',
  generation,
  controlSeed: 'c',
};
/** What the browser sends: the results after a trip through JSON. */
const wire = (results: unknown) => JSON.parse(toJson(results)) as unknown;
const roots = (project?: string): LabRoots => ({
  checkpoints: join(root, 'checkpoints'),
  runs: join(root, 'runs'),
  experiments: join(root, 'experiments'),
  data: join(root, 'data/prepared'),
  ...(project ? { project } : {}),
});

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), 'lab-save-'));
  const prepared = prepareDataset(text, { vocabSize: 280, clean });
  const { manifestHash } = await writePreparedDataset(join(root, 'data/prepared/toy'), prepared, {
    sourceFile: 'toy.txt',
    sourceBytes: new TextEncoder().encode(text),
    clean,
    valFraction: 0.1,
    documentSeparator: null,
    trainedTokenizer: true,
  });
  model = new GPT(withVocab(TEST_TINY_CONFIG, prepared.tokenizer.vocabSize), { seed: 'save' });
  await saveCheckpoint(
    join(root, 'checkpoints/run'),
    1,
    encodeCheckpoint(model, {
      tokenizer: prepared.tokenizer,
      data: { dir: 'data/prepared/toy', manifestHash },
    }),
  );
  val = (await loadDataset(join(root, 'data/prepared/toy'))).val;
  steeringResults = wire(steeringProbe(model, prepared.tokenizer, steering));
});
afterAll(async () => {
  await rm(root, { recursive: true, force: true });
});

describe('saving an Experiment Lab result as a record', () => {
  it('writes manifest, results and report; pnpm exp rerun reproduces the results', async () => {
    const tokenizer = (await loadDataset(join(root, 'data/prepared/toy'))).tokenizer;
    const results = ablationProbe(model, tokenizer, val, ablation);
    const dir = await saveLabRecord(
      root,
      {
        experiment: 'lab-ablation',
        checkpoint: 'run/step-000001',
        backend,
        config: ablation,
        results: wire(results),
      },
      { now: new Date('2026-12-01T10:00:00Z') },
    );
    expect(dir).toBe('experiments/lab-ablation/2026-12-01T10-00-00');
    const manifest = JSON.parse(await readFile(join(root, dir, 'manifest.json'), 'utf8'));
    expect(manifest).toMatchObject({
      format: 'tinygpt-experiment',
      experiment: 'lab-ablation',
      checkpoint: { path: 'checkpoints/run/step-000001' },
      dataset: { dir: 'data/prepared/toy' },
      config: ablation,
    });
    expect(manifest.checkpoint.modelSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(manifest.dataset.manifestHash).toMatch(/^[0-9a-f]{64}$/);
    expect(await readFile(join(root, dir, 'report.md'), 'utf8')).toContain('neuron 3 of layer 1');

    const again = await rerunRecord(root, join(root, dir), REGISTRY, () => {});
    expect(again.differences).toEqual([]);
  });

  it('steering needs no dataset, and its rerun matches too', async () => {
    const tokenizer = (await loadDataset(join(root, 'data/prepared/toy'))).tokenizer;
    const results = steeringProbe(model, tokenizer, steering);
    const dir = await saveLabRecord(
      root,
      {
        experiment: 'lab-steering',
        checkpoint: 'run/step-000001',
        backend,
        config: steering,
        results: wire(results),
      },
      { now: new Date('2026-12-01T10:00:01Z') },
    );
    const manifest = JSON.parse(await readFile(join(root, dir, 'manifest.json'), 'utf8'));
    expect(manifest.dataset).toBeUndefined();
    expect((await rerunRecord(root, join(root, dir), REGISTRY, () => {})).differences).toEqual([]);
  });

  it('a rerun notices results that do not match', async () => {
    const dir = await saveLabRecord(
      root,
      {
        experiment: 'lab-steering',
        checkpoint: 'run/step-000001',
        backend,
        config: steering,
        results: { ...(steeringResults as object), norm: 1 },
      },
      { now: new Date('2026-12-01T10:00:02Z') },
    );
    const again = await rerunRecord(root, join(root, dir), REGISTRY, () => {});
    expect(again.differences.map((d) => d.path)).toEqual(['norm']);
    expect(again.roundingOnly).toBe(false);
  });

  it('a record from another engine may differ in the last bits; one from this engine may not', async () => {
    const r = steeringResults as { norm: number };
    const ulp = r.norm * Number.EPSILON;
    const save = (now: string, results: unknown, userAgent?: string) =>
      saveLabRecord(
        root,
        {
          experiment: 'lab-steering',
          checkpoint: 'run/step-000001',
          backend,
          config: steering,
          results,
        },
        { now: new Date(now), ...(userAgent ? { userAgent } : {}) },
      );
    const ua =
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36';
    const browser = await save('2026-12-01T12:00:00Z', { ...r, norm: r.norm + ulp }, ua);
    const manifest = JSON.parse(await readFile(join(root, browser, 'manifest.json'), 'utf8'));
    expect(manifest.environment).toEqual({ runtime: 'browser', engine: 'Chrome 158', backend });
    const rerun = await rerunRecord(root, join(root, browser), REGISTRY, () => {});
    expect(rerun.differences.map((d) => d.path)).toEqual(['norm']);
    expect(rerun.roundingOnly).toBe(true);
    expect(rerun.engines).toEqual({
      recorded: 'Chrome 158',
      rerun: expect.stringMatching(/^Node .* \(V8 /),
    });

    const far = await save('2026-12-01T12:00:01Z', { ...r, norm: r.norm * (1 + 1e-9) }, ua);
    expect((await rerunRecord(root, join(root, far), REGISTRY, () => {})).roundingOnly).toBe(false);

    // The same engine must reproduce every bit.
    const dir = await save('2026-12-01T12:00:02Z', { ...r, norm: r.norm + ulp }, ua);
    const path = join(root, dir, 'manifest.json');
    const m = JSON.parse(await readFile(path, 'utf8'));
    const { NODE_ENVIRONMENT } = await import('../../src/node/experiments/manifest');
    await writeFile(path, JSON.stringify({ ...m, environment: NODE_ENVIRONMENT }));
    expect((await rerunRecord(root, join(root, dir), REGISTRY, () => {})).roundingOnly).toBe(false);
  });

  it('refuses other experiments, malformed configs, bad checkpoints and overwriting', async () => {
    const request = {
      experiment: 'lab-steering',
      checkpoint: 'run/step-000001',
      backend,
      config: steering,
      results: steeringResults,
    };
    const save = (changes: Record<string, unknown>, now = new Date('2026-12-01T11:00:00Z')) =>
      saveLabRecord(root, { ...request, ...changes } as typeof request, { now });
    await expect(save({ experiment: 'ablation' })).rejects.toThrow(/only the Lab's experiments/);
    await expect(save({ config: { ...steering, extra: 1 } })).rejects.toThrow(/extra: unknown key/);
    await expect(save({ config: { ...steering, layer: '1' } })).rejects.toThrow(
      /config\.layer: expected number, got string/,
    );
    await expect(save({ config: { ...steering, groupA: [1] } })).rejects.toThrow(
      /config\.groupA\[0\]: expected string/,
    );
    const { scale: _, ...noScale } = steering;
    await expect(save({ config: noScale })).rejects.toThrow(/scale: missing/);
    await expect(save({ checkpoint: '../run/step-000001' })).rejects.toThrow(SaveError);
    await expect(save({ checkpoint: 'run/..' })).rejects.toThrow(SaveError);
    await expect(save({ checkpoint: 'run/step-000009' })).rejects.toMatchObject({ status: 404 });
    await expect(save({ results: null })).rejects.toThrow(/results missing/);
    await expect(save({ results: { norm: 1 } })).rejects.toThrow(/do not have the form/);
    await expect(save({ backend: 'webgpu' })).rejects.toThrow(
      /backend must be one of cpu, wasm-simd/,
    );
    await save({});
    await expect(save({})).rejects.toMatchObject({ status: 409 });
    expect(existsSync(join(root, 'experiments/ablation'))).toBe(false);
  });

  it('the lab server: 201 with the rerun command, 400/405/413 otherwise', async () => {
    const body = JSON.stringify({
      experiment: 'lab-steering',
      checkpoint: 'run/step-000001',
      backend,
      config: steering,
      results: steeringResults,
    });
    expect((await handleLabSave(body, roots())).status).toBe(405); // no project root: read-only
    const ok = await handleLabSave(body, roots(root));
    expect(ok.status).toBe(201);
    expect(JSON.parse(ok.body as string)).toMatchObject({
      rerun: expect.stringMatching(/^pnpm exp rerun experiments\/lab-steering\//),
    });
    expect((await handleLabSave('{nope', roots(root))).status).toBe(400);
    expect((await handleLabSave('x'.repeat(MAX_SAVE_BYTES + 1), roots(root))).status).toBe(413);
    const bad = await handleLabSave(body.replace('lab-steering', 'steering'), roots(root));
    expect(bad.status).toBe(400);
  });
});
