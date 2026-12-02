import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { meanLoss } from '../../src/interp/ablation';
import { encodeCheckpoint } from '../../src/io/checkpoint';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import {
  type ExperimentContext,
  InputError,
  migrateRecord,
  prepareContext,
  type Runner,
  rerunRecord,
  runExperiment,
  writeRecord,
} from '../../src/node/experiments/framework';
import { saveCheckpoint } from '../../src/node/fs-checkpoint';
import { writePreparedDataset } from '../../src/node/fs-dataset';
import { prepareDataset } from '../../src/training/dataset';

let root: string;
const text =
  'Now is the winter of our discontent made glorious summer by this sun of York. '.repeat(30);
const clean = { normalizeNewlines: true, stripControl: true, nfc: true, collapseBlankLines: true };

/** A small deterministic experiment, plus a value that changes every run (like a timing). */
const toy: Runner<{ batches: number }> = {
  name: 'toy',
  description: 'loss of the checkpoint on the validation split',
  needs: { checkpoint: true, dataset: 'prepared' },
  defaults: { batches: 1 },
  volatile: ['seconds'],
  useWorkers: false,
  async run(ctx: ExperimentContext, config) {
    const { model } = ctx.checkpoint as NonNullable<ExperimentContext['checkpoint']>;
    const data = (ctx.dataset as NonNullable<ExperimentContext['dataset']>).data;
    const loss = meanLoss(model, data.val, [], {
      batchSize: 2,
      seqLen: 16,
      maxBatches: config.batches,
    }).loss;
    // One sequence's logits: sensitive to how the matmuls round.
    const ids = Array.from(data.val.slice(0, 16));
    const logits = Array.from(model.forward(ids, { B: 1, T: 16 }).logits.data);
    return {
      results: { loss, logits, tokens: data.val.length, seconds: Math.random() },
      report: (m) => `# ${m.runId}\n`,
    };
  },
  fromLegacy: (legacy) => ({
    config: { batches: legacy.batches as number },
    checkpoint: legacy.checkpoint as string,
  }),
};
const registry = { toy: toy as unknown as Runner };

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), 'exp-'));
  const prepared = prepareDataset(text, { vocabSize: 280, clean });
  await writePreparedDataset(join(root, 'data/prepared/toy'), prepared, {
    sourceFile: 'toy.txt',
    sourceBytes: new TextEncoder().encode(text),
    clean,
    valFraction: 0.1,
    documentSeparator: null,
    trainedTokenizer: true,
  });
  const model = new GPT(withVocab(TEST_TINY_CONFIG, prepared.tokenizer.vocabSize), { seed: 'exp' });
  await saveCheckpoint(
    join(root, 'checkpoints/run'),
    1,
    encodeCheckpoint(model, {
      tokenizer: prepared.tokenizer,
      data: { dir: 'data/prepared/toy', manifestHash: 'x' },
    }),
  );
});
afterAll(async () => {
  await rm(root, { recursive: true, force: true });
});

async function record() {
  const ctx = await prepareContext(root, toy as unknown as Runner, {
    ckpt: 'checkpoints/run/step-000001',
    data: 'data/prepared/toy',
    log: () => {},
  });
  const { manifest, output } = await runExperiment(root, toy, ctx, { batches: 2 }, 'test');
  return { dir: await writeRecord(root, manifest, output), manifest };
}

describe('experiment framework', () => {
  it('records checkpoint, dataset, config and code version, and a rerun reproduces the results', async () => {
    const { dir, manifest } = await record();
    expect(manifest).toMatchObject({
      format: 'tinygpt-experiment',
      experiment: 'toy',
      config: { batches: 2 },
      checkpoint: { path: 'checkpoints/run/step-000001' },
      dataset: { dir: 'data/prepared/toy' },
    });
    expect(manifest.checkpoint?.modelSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(await readFile(join(dir, 'report.md'), 'utf8')).toBe(`# ${manifest.runId}\n`);
    const again = await rerunRecord(root, dir, registry, () => {});
    expect(again.differences).toEqual([]); // `seconds` differs but is volatile
  });

  it('reports every changed result value', async () => {
    const { dir } = await record();
    const results = JSON.parse(await readFile(join(dir, 'results.json'), 'utf8'));
    await writeFile(
      join(dir, 'results.json'),
      JSON.stringify({ ...results, loss: results.loss + 1e-12 }),
    );
    const again = await rerunRecord(root, dir, registry, () => {});
    expect(again.differences.map((d) => d.path)).toEqual(['loss']);
  });

  it('says clearly when the checkpoint or the dataset is missing or changed', async () => {
    const { dir } = await record();
    const manifestPath = join(dir, 'manifest.json');
    const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));

    await writeFile(
      manifestPath,
      JSON.stringify({
        ...manifest,
        checkpoint: { ...manifest.checkpoint, modelSha256: 'beef'.repeat(16) },
      }),
    );
    await expect(rerunRecord(root, dir, registry, () => {})).rejects.toThrow(
      /has changed since the record was made/,
    );

    await writeFile(
      manifestPath,
      JSON.stringify({
        ...manifest,
        checkpoint: { ...manifest.checkpoint, path: 'checkpoints/run/step-000099' },
      }),
    );
    await expect(rerunRecord(root, dir, registry, () => {})).rejects.toThrow(
      /step-000099 not found/,
    );

    await writeFile(
      manifestPath,
      JSON.stringify({
        ...manifest,
        dataset: { ...manifest.dataset, manifestHash: 'beef'.repeat(16) },
      }),
    );
    await expect(rerunRecord(root, dir, registry, () => {})).rejects.toThrow(InputError);
    await expect(rerunRecord(root, dir, registry, () => {})).rejects.toThrow(
      /differs from the one recorded/,
    );

    await writeFile(
      manifestPath,
      JSON.stringify({ ...manifest, dataset: { dir: 'data/prepared/gone', manifestHash: 'x' } }),
    );
    await expect(rerunRecord(root, dir, registry, () => {})).rejects.toThrow(
      /dataset data\/prepared\/gone not found/,
    );

    await writeFile(manifestPath, JSON.stringify({ ...manifest, experiment: 'nope' }));
    await expect(rerunRecord(root, dir, registry, () => {})).rejects.toThrow(
      /no runner for experiment "nope"/,
    );
  });

  it('records the matmul numerics and reruns with them (wasm-simd bit-identical, cpu not)', async () => {
    const ctx = await prepareContext(root, toy as unknown as Runner, {
      ckpt: 'checkpoints/run/step-000001',
      data: 'data/prepared/toy',
      log: () => {},
    });
    const { manifest, output } = await runExperiment(
      root,
      toy,
      ctx,
      { batches: 2 },
      'test',
      'wasm-simd',
    );
    expect(manifest.environment?.backend).toBe('wasm-simd');
    const dir = await writeRecord(root, { ...manifest, runId: 'wasm' }, output);
    expect((await rerunRecord(root, dir, registry, () => {})).differences).toEqual([]);
    // The same record rerun on the CPU kernels differs in the last bits, and that is reported:
    // the engine is the same, so it is not excused as engine rounding.
    const path = join(dir, 'manifest.json');
    const m = JSON.parse(await readFile(path, 'utf8'));
    await writeFile(
      path,
      JSON.stringify({ ...m, environment: { ...m.environment, backend: 'cpu' } }),
    );
    const cpu = await rerunRecord(root, dir, registry, () => {});
    expect(cpu.differences.length).toBeGreaterThan(0);
    expect(cpu.differences.every((d) => /^(loss|logits\.\d+)$/.test(d.path))).toBe(true);
    expect(cpu.roundingOnly).toBe(false);
  });

  it('migrates a record written before the framework, then reruns it', async () => {
    const { dir } = await record();
    const results = await readFile(join(dir, 'results.json'), 'utf8');
    const legacy = {
      experiment: 'toy',
      runId: 'old',
      createdAt: '2026-01-01T00:00:00Z',
      checkpoint: 'checkpoints/run/step-000001',
      batches: 2,
      data: { dir: 'data/prepared/toy' },
    };
    const legacyDir = join(root, 'experiments/toy/old');
    await writeFile(join(dir, 'results.json'), results); // keep
    await rm(legacyDir, { recursive: true, force: true });
    await import('node:fs/promises').then((fs) => fs.mkdir(legacyDir, { recursive: true }));
    await writeFile(join(legacyDir, 'manifest.json'), JSON.stringify(legacy));
    await writeFile(join(legacyDir, 'summary.json'), results); // results under the old name
    expect(await migrateRecord(root, legacyDir, registry)).toBe('migrated');
    expect(await migrateRecord(root, legacyDir, registry)).toBe('already current');
    const migrated = JSON.parse(await readFile(join(legacyDir, 'manifest.json'), 'utf8'));
    expect(migrated).toMatchObject({
      format: 'tinygpt-experiment',
      config: { batches: 2 },
      legacy,
      checkpoint: { step: null }, // saved without training state
    });
    expect((await rerunRecord(root, legacyDir, registry, () => {})).differences).toEqual([]);
  });
});
