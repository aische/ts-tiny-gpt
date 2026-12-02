import { describe, expect, it } from 'vitest';
import { estimateFlops, TEST_TINY_CONFIG } from '../../src/model/config';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';
import type { EvalRecord, TrainStepRecord } from '../../src/training/metrics';
import {
  configDiff,
  type DatasetManifest,
  defaultUnit,
  duration,
  evalLoss,
  type LoadedRun,
  parseMetrics,
  type RunConfig,
  runCurves,
  si,
  summarize,
  ValBytes,
  validationTextKey,
} from '../../web/src/compare';

const text = [
  'Café au lait, naïve façade — “quoted” text. ',
  'The old man looked at the sea, and the sea looked back. 😀 ',
  'It was the best of times, it was the worst of times. ',
]
  .map((s) => s.repeat(12))
  .join(END_OF_TEXT);
const tokenizer = (vocabSize: number) =>
  new Tokenizer(trainBpe(text, { vocabSize, specialTokens: [END_OF_TEXT] }));
const utf8 = (s: string) => new TextEncoder().encode(s).length;

const config = (over: Partial<RunConfig> = {}, vocabSize = 300): RunConfig => ({
  run: 'a',
  model: { preset: 'tiny', config: { ...TEST_TINY_CONFIG, vocabSize }, params: 12345 },
  train: { steps: 4, batchSize: 2, seqLen: 8, gradAccumSteps: 1, evalBatches: 2, lr: 0.003 },
  data: { dir: 'data/prepared/x', manifestHash: 'h', trainTokens: 1000, valTokens: 100 },
  runtime: { backend: 'wasm-simd' },
  ...over,
});
const step = (s: number): TrainStepRecord => ({
  type: 'train',
  step: s,
  lr: 1e-3,
  trainLoss: 5 - s / 10,
  gradNorm: 0.5,
  clipped: false,
  paramNorm: 40,
  updateRatio: 0.01,
  tokensSeen: s * 16,
  tokensPerSec: 100,
  stepMs: 500,
  elapsedMs: s * 500,
});
const ev = (s: number, valLoss: number, valTokens = 32): EvalRecord => ({
  type: 'eval',
  step: s,
  valLoss,
  valTokens,
  evalMs: 10,
});

describe('bytes of the validation text', () => {
  it('counts UTF-8 bytes per token, special tokens as 0', () => {
    const tok = tokenizer(300);
    const ids = tok.encode(text, { allowSpecial: true });
    const bytes = new ValBytes(ids, tok);
    expect(bytes.tokens).toBe(ids.length);
    expect(bytes.total).toBe(utf8(text.split(END_OF_TEXT).join('')));
    // An evaluation over n tokens predicts val[1 … n].
    const n = 40;
    const span = ids.slice(1, n + 1);
    expect(bytes.targets(n)).toBe(span.reduce((a, id) => a + tok.tokenBytes(id).length, 0));
    expect(bytes.targets(10 ** 9)).toBe(bytes.total - tok.tokenBytes(ids[0] as number).length);
  });

  it('the same text has the same bytes under any vocabulary, so bits per byte compares them', () => {
    const [small, large] = [tokenizer(270), tokenizer(400)];
    const a = new ValBytes(small.encode(text, { allowSpecial: true }), small);
    const b = new ValBytes(large.encode(text, { allowSpecial: true }), large);
    expect(a.total).toBe(b.total);
    expect(a.tokens).toBeGreaterThan(b.tokens);
    // Equal loss per byte means a higher loss per token for the larger vocabulary.
    const bpb = 1.9;
    const nats = (v: ValBytes) => ((bpb * Math.LN2) / v.tokens) * v.total;
    const all = (v: ValBytes) => ev(0, nats(v), v.tokens - 1);
    expect(nats(b)).toBeGreaterThan(nats(a));
    const exact = (v: ValBytes) =>
      ((all(v).valLoss / Math.LN2) * (v.tokens - 1)) / v.targets(v.tokens - 1);
    expect(evalLoss(all(a), 'bpb', a)).toBeCloseTo(exact(a), 12);
    expect(evalLoss(all(b), 'bpb', b)).toBeCloseTo(exact(b), 12);
    expect(evalLoss(all(a), 'bpb', null)).toBeNull();
    expect(evalLoss(all(a), 'nats', null)).toBe(all(a).valLoss);
  });
});

describe('curves and summaries', () => {
  const tok = tokenizer(300);
  const ids = tok.encode(text, { allowSpecial: true });
  const metrics = [ev(0, 6), step(1), step(2), ev(2, 4.5), step(3), step(4), ev(4, 4)]
    .map((r) => JSON.stringify(r))
    .join('\n');
  const run = (): LoadedRun => ({
    config: config(),
    ...parseMetrics(`${metrics}\n{"type":"tr`), // a line still being written is skipped
    bytes: new ValBytes(ids, tok),
  });

  it('puts evaluations on steps, tokens, training time or FLOPs', () => {
    const r = run();
    const perToken = estimateFlops(r.config.model.config, 2, 8).trainingStep / 16;
    expect(runCurves(r, 'steps', 'nats').val).toEqual([
      { x: 0, y: 6 },
      { x: 2, y: 4.5 },
      { x: 4, y: 4 },
    ]);
    expect(runCurves(r, 'tokens', 'nats').val.map((p) => p.x)).toEqual([0, 32, 64]);
    expect(runCurves(r, 'time', 'nats').val.map((p) => p.x)).toEqual([0, 1, 2]);
    expect(runCurves(r, 'flops', 'nats').val.map((p) => p.x)).toEqual([
      0,
      32 * perToken,
      64 * perToken,
    ]);
    const bpb = runCurves(r, 'steps', 'bpb').val;
    expect(bpb[2]?.y).toBeCloseTo(((4 / Math.LN2) * 32) / (r.bytes as ValBytes).targets(32), 12);
    // Training loss: a 25-step trailing mean, in bits per byte with the validation text's bytes per token.
    const train = runCurves(r, 'steps', 'nats').train;
    expect(train.map((p) => p.x)).toEqual([1, 2, 3, 4]);
    expect(train[1]?.y).toBeCloseTo((4.9 + 4.8) / 2, 12);
  });

  it('summarizes the final state', () => {
    const s = summarize(run());
    expect(s).toMatchObject({
      steps: 4,
      totalSteps: 4,
      finished: true,
      tokensSeen: 64,
      trainingSeconds: 2,
      tokensPerSec: 32,
      last: { step: 4, nats: 4, valTokens: 32 },
      best: { step: 4, nats: 4 },
    });
    expect(s.last?.bpb).toBeCloseTo(((4 / Math.LN2) * 32) / (run().bytes as ValBytes).targets(32));
    const stopped = summarize({
      ...run(),
      config: config({ train: { ...config().train, steps: 10 } }),
    });
    expect(stopped.finished).toBe(false);
    expect(summarize({ ...run(), bytes: null }).last?.bpb).toBeNull();
  });
});

describe('comparing configurations', () => {
  it('lists every key and marks those that differ', () => {
    const a = config();
    const b = config({ run: 'b', runtime: {} }, 400);
    const rows = configDiff([a, b]);
    const row = (k: string) => rows.find((r) => r.key === k);
    expect(row('model.vocabSize')).toEqual({
      key: 'model.vocabSize',
      values: ['300', '400'],
      differs: true,
    });
    expect(row('train.lr')?.differs).toBe(false);
    expect(row('runtime.backend')?.values).toEqual(['wasm-simd', '–']);
  });

  it('defaults to bits per byte, with a reason, when tokens mean different amounts of text', () => {
    expect(defaultUnit([config(), config({ run: 'b' })])).toEqual({ unit: 'nats', reason: null });
    const vocab = defaultUnit([config({}, 2000), config({ run: 'b' }, 8000)]);
    expect(vocab.unit).toBe('bpb');
    expect(vocab.reason).toMatch(/different vocabularies \(2,000, 8,000 tokens\)/);
    const data = defaultUnit([
      config(),
      config({ run: 'b', data: { ...config().data, dir: 'data/prepared/y' } }),
    ]);
    expect(data.unit).toBe('bpb');
    expect(data.reason).toMatch(/different datasets/);
  });

  it('recognizes datasets with the same validation text', () => {
    const m = (sha: string, vocab: number): DatasetManifest & { vocab: number } => ({
      source: { sha256: sha },
      cleaning: { nfc: true },
      split: { mode: 'documents', valDocuments: 6 },
      vocab,
    });
    expect(validationTextKey(m('a', 2000))).toBe(validationTextKey(m('a', 8000)));
    expect(validationTextKey(m('a', 2000))).not.toBe(validationTextKey(m('b', 2000)));
  });

  it('formats axis ticks', () => {
    expect([0, 950, 5e5, 1.32e6, 4.3e13].map(si)).toEqual(['0', '950', '500k', '1.3M', '43T']);
    expect([42, 600, 3900].map(duration)).toEqual(['42 s', '10 min', '1 h 05']);
  });
});
