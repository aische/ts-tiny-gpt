import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { decodeSweep } from '../../src/interp/neuron-store';
import { SparseAutoencoder } from '../../src/interp/sae';
import { encodeCheckpoint } from '../../src/io/checkpoint';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import {
  prepareContext,
  type Runner,
  rerunRecord,
  runExperiment,
  writeRecord,
} from '../../src/node/experiments/framework';
import { REGISTRY } from '../../src/node/experiments/registry';
import { sae } from '../../src/node/experiments/sae';
import { saveCheckpoint } from '../../src/node/fs-checkpoint';
import { writePreparedDataset } from '../../src/node/fs-dataset';
import { prepareDataset } from '../../src/training/dataset';

let root: string;
const text =
  'Now is the winter of our discontent made glorious summer by this sun of York. And all the clouds that lour’d upon our house in the deep bosom of the ocean buried. '.repeat(
    25,
  );
const clean = { normalizeNewlines: true, stripControl: true, nfc: true, collapseBlankLines: true };
const config = {
  ...sae.defaults,
  layer: 1,
  expansion: 2,
  trainTokens: 600,
  epochs: 3,
  batchSize: 64,
  lr: 1e-2,
  l1: 0.5,
  minContext: 4,
  lossBatches: 1,
  topK: 5,
  examples: 2,
  caseNeuron: 5,
};

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), 'sae-'));
  const prepared = prepareDataset(text, { vocabSize: 300, clean });
  const { manifestHash } = await writePreparedDataset(join(root, 'data/prepared/toy'), prepared, {
    sourceFile: 'toy.txt',
    sourceBytes: new TextEncoder().encode(text),
    clean,
    valFraction: 0.2,
    documentSeparator: null,
    trainedTokenizer: true,
  });
  const model = new GPT(withVocab(TEST_TINY_CONFIG, prepared.tokenizer.vocabSize), { seed: 'sae' });
  await saveCheckpoint(
    join(root, 'checkpoints/run'),
    1,
    encodeCheckpoint(model, {
      tokenizer: prepared.tokenizer,
      data: { dir: 'data/prepared/toy', manifestHash },
    }),
  );
});
afterAll(async () => {
  await rm(root, { recursive: true, force: true });
});

describe('the sae experiment', () => {
  it('trains, evaluates, sweeps features, writes its files, and reruns bit-identically', async () => {
    const ctx = await prepareContext(root, sae as unknown as Runner, {
      ckpt: 'checkpoints/run/step-000001',
      log: () => {},
    });
    const { manifest, output } = await runExperiment(root, sae, ctx, config, 'test');
    const dir = await writeRecord(root, manifest, output);
    const results = JSON.parse(await readFile(join(dir, 'results.json'), 'utf8'));
    expect(results).toMatchObject({ site: 'blocks.1.mlp.hook_post', neurons: 64, features: 128 });
    expect(results.training.length).toBeGreaterThan(0);
    expect(results.evaluation.fve).toBeLessThanOrEqual(1);
    expect(
      results.evaluation.frequency.reduce(
        (s: number, b: { features: number }) => s + b.features,
        0,
      ),
    ).toBe(128);
    expect(results.loss.clean).toBeGreaterThan(0);
    expect(results.examples.features.length).toBeLessThanOrEqual(2);
    expect(results.caseStudy.neuron.unit).toBe(5);
    expect(results.caseStudy.features).toHaveLength(4);

    const weights = SparseAutoencoder.fromSafetensors(await readFile(join(dir, 'sae.safetensors')));
    expect(weights.nFeatures).toBe(128);
    const store = decodeSweep({
      'neurons.safetensors': await readFile(join(dir, 'features.safetensors')),
      'neurons.json': await readFile(join(dir, 'features.json'), 'utf8'),
    });
    expect(store.meta.dFF).toBe(128);
    expect(store.meta.source?.kind).toBe('sae-features');
    expect(store.meta.source?.decoderTop).toHaveLength(128);
    expect(await readFile(join(dir, 'report.md'), 'utf8')).toContain('Loss recovered');

    const again = await rerunRecord(root, dir, REGISTRY, () => {});
    expect(again.differences).toEqual([]);
    expect(again.files.map((f) => [f.name, f.identical])).toEqual([
      ['sae.safetensors', true],
      ['features.safetensors', true],
      ['features.json', true],
    ]);
  });
});
