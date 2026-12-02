import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { encodeCheckpoint } from '../../src/io/checkpoint';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { corpusStudy } from '../../src/node/experiments/corpus-study';
import {
  prepareContext,
  type Runner,
  rerunRecord,
  runExperiment,
  writeRecord,
} from '../../src/node/experiments/framework';
import { REGISTRY } from '../../src/node/experiments/registry';
import { saveCheckpoint } from '../../src/node/fs-checkpoint';
import { loadDataset, writePreparedDataset } from '../../src/node/fs-dataset';
import { prepareDataset } from '../../src/training/dataset';
import type { EvalRecord, TrainStepRecord } from '../../src/training/metrics';
import { DEFAULT_TRAIN_CONFIG, Trainer } from '../../src/training/trainer';

let root: string;
const books = [
  'It was the best of times, it was the worst of times, it was the age of wisdom. ',
  'Call me Ishmael. Some years ago, never mind how long precisely, I went to sea. ',
  'It is a truth universally acknowledged that a single man must be in want of a wife. ',
  'Happy families are all alike; every unhappy family is unhappy in its own way. ',
].map((b) => b.repeat(40));
const clean = { normalizeNewlines: true, stripControl: true, nfc: true, collapseBlankLines: true };
const train = {
  ...DEFAULT_TRAIN_CONFIG,
  steps: 6,
  batchSize: 2,
  seqLen: 16,
  warmupSteps: 1,
  evalEvery: 3,
  evalBatches: 2,
  ckptEvery: 100,
};

async function prepare(vocab: number) {
  const prepared = prepareDataset(books.join('<|book|>'), {
    vocabSize: vocab,
    clean,
    documentSeparator: '<|book|>',
    valDocuments: 1,
  });
  const dir = `data/prepared/books-${vocab}`;
  const { manifestHash } = await writePreparedDataset(join(root, dir), prepared, {
    sourceFile: 'books.txt',
    sourceBytes: new TextEncoder().encode(books.join('<|book|>')),
    clean,
    valFraction: 0.25,
    documentSeparator: '<|book|>',
    trainedTokenizer: true,
  });
  return { dir, manifestHash };
}

/** A short real training run, written the way pnpm train writes it. */
async function trainRun(
  name: string,
  data: { dir: string; manifestHash: string },
  nLayer: number,
  dModel: number,
) {
  const dataset = await loadDataset(join(root, data.dir));
  const config = {
    ...withVocab(TEST_TINY_CONFIG, dataset.tokenizer.vocabSize),
    nLayer,
    dModel,
    nHead: dModel / 8,
    dFF: 4 * dModel,
  };
  const model = new GPT(config, { seed: name });
  const lines: string[] = [];
  const trainer = new Trainer(model, { train: dataset.train, val: dataset.val }, train, {
    onStep: (r: TrainStepRecord) => lines.push(JSON.stringify(r)),
    onEval: (r: EvalRecord) => lines.push(JSON.stringify(r)),
    onCheckpoint: async (t) => {
      await saveCheckpoint(
        join(root, 'checkpoints', name),
        t.step,
        encodeCheckpoint(t.model, { trainer: t, tokenizer: dataset.tokenizer, run: name, data }),
      );
    },
  });
  await trainer.run();
  await mkdir(join(root, 'runs', name), { recursive: true });
  await writeFile(join(root, 'runs', name, 'metrics.jsonl'), `${lines.join('\n')}\n`);
  await writeFile(
    join(root, 'runs', name, 'config.json'),
    JSON.stringify({ run: name, train, data: { ...data, trainTokens: dataset.train.length } }),
  );
}

const config = {
  tokenizerRuns: ['v300', 'v400'],
  depthRuns: ['v400', 'v400-L1'],
  widthRuns: ['v400', 'v400-d32'],
  evalBatchSize: 4,
};

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), 'corpus-study-'));
  const small = await prepare(300);
  const large = await prepare(400);
  await trainRun('v300', small, 2, 16);
  await trainRun('v400', large, 2, 16);
  await trainRun('v400-L1', large, 1, 16);
  await trainRun('v400-d32', large, 2, 32);
});
afterAll(async () => {
  await rm(root, { recursive: true, force: true });
});

describe('the corpus study', () => {
  it('evaluates every final checkpoint in bits per byte, charts the runs, and reruns identically', async () => {
    const ctx = await prepareContext(root, corpusStudy as unknown as Runner, { log: () => {} });
    const { manifest, output } = await runExperiment(root, corpusStudy, ctx, config, 'test');
    const dir = await writeRecord(root, manifest, output);
    const results = JSON.parse(await readFile(join(dir, 'results.json'), 'utf8'));
    expect(results.runs.map((x: { run: string }) => x.run)).toEqual([
      'v300',
      'v400',
      'v400-L1',
      'v400-d32',
    ]);
    for (const x of results.runs) {
      // bits per byte = (nats per token / ln 2) · (tokens / bytes) of the validation text
      expect(x.bitsPerByte).toBeCloseTo(x.valLoss / Math.LN2 / x.bytesPerToken, 3);
      expect(x.curve.at(-1).step).toBe(6);
    }
    // The validation text is the same book for both vocabularies: same bytes, different token counts.
    const [a, b] = results.tokenizer;
    expect(results.runs[0].valBytes).toBe(results.runs[1].valBytes);
    expect(a.bytesPerToken).toBeLessThan(b.bytesPerToken);
    expect(results.depth.map((x: { layers: number }) => x.layers)).toEqual([2, 1]);
    expect(results.width.map((x: { params: number }) => x.params)[1]).toBeGreaterThan(
      results.width[0].params,
    );
    for (const f of ['params.svg', 'compute.svg', 'curves.svg'])
      expect(await readFile(join(dir, f), 'utf8')).toMatch(/^<svg /);
    expect(manifest.inputs?.runs).toHaveLength(4);
    const again = await rerunRecord(root, dir, REGISTRY, () => {});
    expect(again.differences).toEqual([]);
    expect(again.files.every((f) => f.identical)).toBe(true);
  });

  it('refuses unfinished or changed runs', async () => {
    const ctx = await prepareContext(root, corpusStudy as unknown as Runner, { log: () => {} });
    await expect(
      runExperiment(root, corpusStudy, ctx, { ...config, tokenizerRuns: ['missing'] }, 'test'),
    ).rejects.toThrow(/runs\/missing not found/);
    const path = join(root, 'runs', 'v300', 'config.json');
    const saved = await readFile(path, 'utf8');
    await writeFile(path, JSON.stringify({ ...JSON.parse(saved), train: { ...train, steps: 10 } }));
    await expect(runExperiment(root, corpusStudy, ctx, config, 'test')).rejects.toThrow(
      /v300 is not finished \(checkpoint at step 6 of 10\)/,
    );
    await writeFile(path, saved);
  });
});
