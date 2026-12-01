import { describe, expect, it } from 'vitest';
import { Rng } from '../../src/util/rng';
import { MetricsFeed, movingAverage, progress, runStatus } from '../../web/src/metrics';

const train = (step: number, extra = {}) => ({
  type: 'train',
  step,
  lr: 1e-3,
  trainLoss: 5 - step / 100,
  gradNorm: 0.5,
  clipped: false,
  paramNorm: 40,
  updateRatio: 0.01,
  tokensSeen: step * 2048,
  tokensPerSec: 1200,
  stepMs: 1600,
  elapsedMs: step * 1600,
  ...extra,
});
const evalRecord = (step: number) => ({
  type: 'eval',
  step,
  valLoss: 6 - step / 100,
  valTokens: 38528,
  evalMs: 13000,
});

function file(): string {
  const lines = [JSON.stringify(evalRecord(0))];
  for (let s = 1; s <= 30; s++) {
    lines.push(
      JSON.stringify(
        train(s, s % 10 === 0 ? { layerGradNorms: { wte: 0.5, 'blocks.0': 0.2 } } : {}),
      ),
    );
    if (s % 10 === 0) lines.push(JSON.stringify(evalRecord(s)));
  }
  return `${lines.join('\n')}\n`;
}

describe('MetricsFeed', () => {
  it('parses the same records however the bytes are chunked, including mid-line and mid-character', () => {
    const text = file().replace('"train"', '"train", "note": "Æ°ü→"'); // a multi-byte character to split
    const bytes = new TextEncoder().encode(text);
    const whole = new MetricsFeed();
    expect(whole.push(bytes)).toBe(34);
    expect(whole.train.map((r) => r.step)).toEqual(Array.from({ length: 30 }, (_, i) => i + 1));
    expect(whole.eval.map((r) => r.step)).toEqual([0, 10, 20, 30]);
    const rng = new Rng('chunks');
    for (let trial = 0; trial < 50; trial++) {
      const feed = new MetricsFeed();
      let at = 0;
      while (at < bytes.length) {
        const n = 1 + rng.int(40);
        feed.push(bytes.subarray(at, at + n));
        at += n;
      }
      expect(feed.train).toEqual(whole.train);
      expect(feed.eval).toEqual(whole.eval);
      expect(feed.bytes).toBe(bytes.length);
    }
  });

  it('keeps an incomplete last line until it is finished', () => {
    const feed = new MetricsFeed();
    const line = JSON.stringify(train(1));
    expect(feed.push(new TextEncoder().encode(line.slice(0, 20)))).toBe(0);
    expect(feed.push(new TextEncoder().encode(`${line.slice(20)}\n`))).toBe(1);
    expect(feed.train[0]?.step).toBe(1);
  });
});

describe('dashboard helpers', () => {
  it('smooths with a trailing moving average', () => {
    const pts = [1, 2, 3, 4, 5].map((y, x) => ({ x, y }));
    expect(movingAverage(pts, 2).map((p) => p.y)).toEqual([1, 1.5, 2.5, 3.5, 4.5]);
    expect(movingAverage(pts, 10).at(-1)?.y).toBe(3);
  });

  it('estimates progress and time left from recent steps and evaluations', () => {
    const feed = new MetricsFeed();
    feed.push(new TextEncoder().encode(file()));
    const p = progress(feed.train, feed.eval, 100, 10);
    expect(p).toMatchObject({
      step: 30,
      total: 100,
      fraction: 0.3,
      msPerStep: 1600,
      tokensPerSec: 1200,
      elapsedMs: 48000,
    });
    expect(p.etaMs).toBe(70 * 1600 + 7 * 13000); // 70 steps and 7 more evaluations (40 … 100)
  });

  it('tells running, stopped and finished runs apart', () => {
    expect(runStatus(30, 100, 1_000, 5_000)).toBe('running');
    expect(runStatus(30, 100, 1_000, 500_000)).toBe('stopped');
    expect(runStatus(100, 100, 1_000, 5_000)).toBe('finished');
    expect(runStatus(0, 100, null, 5_000)).toBe('empty');
  });
});
