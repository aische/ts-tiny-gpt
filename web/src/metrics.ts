/**
 * Following a training run's metrics.jsonl (issue 707). The dashboard fetches
 * only the bytes appended since last time (`?from=`), so `MetricsFeed` takes
 * raw byte chunks: it decodes UTF-8 across chunk boundaries and keeps an
 * incomplete last line until its end arrives.
 */
import type { EvalRecord, TrainStepRecord } from '../../src/training/metrics';

export class MetricsFeed {
  /** Bytes consumed so far (the next `from` offset). */
  bytes = 0;
  readonly train: TrainStepRecord[] = [];
  readonly eval: EvalRecord[] = [];
  private partial = '';
  private decoder = new TextDecoder();

  /** Add newly fetched bytes; returns how many complete records they finished. */
  push(chunk: Uint8Array): number {
    this.bytes += chunk.length;
    const text = this.partial + this.decoder.decode(chunk, { stream: true });
    const lines = text.split('\n');
    this.partial = lines.pop() ?? '';
    let added = 0;
    for (const line of lines) {
      if (line.trim() === '') continue;
      const record = JSON.parse(line) as TrainStepRecord | EvalRecord;
      if (record.type === 'train') this.train.push(record);
      else if (record.type === 'eval') this.eval.push(record);
      added++;
    }
    return added;
  }
}

export interface Point {
  x: number;
  y: number;
}

/** Trailing moving average over `window` points (shorter at the start). */
export function movingAverage(points: Point[], window: number): Point[] {
  let sum = 0;
  return points.map((p, i) => {
    sum += p.y;
    if (i >= window) sum -= (points[i - window] as Point).y;
    return { x: p.x, y: sum / Math.min(i + 1, window) };
  });
}

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length === 0 ? 0 : (s[Math.floor(s.length / 2)] as number);
};

export interface Progress {
  step: number;
  total: number;
  fraction: number;
  /** Training time so far (excludes evaluation). */
  elapsedMs: number;
  /** Median of the last 20 steps. */
  msPerStep: number;
  tokensPerSec: number;
  /** Remaining steps × msPerStep, plus the remaining evaluations at their median duration. */
  etaMs: number;
}

export function progress(
  train: TrainStepRecord[],
  evals: EvalRecord[],
  total: number,
  evalEvery: number,
): Progress {
  const last = train.at(-1);
  const step = last?.step ?? 0;
  const recent = train.slice(-20);
  const msPerStep = median(recent.map((r) => r.stepMs));
  const evalMs = median(evals.slice(-5).map((e) => e.evalMs));
  const remainingEvals = Math.max(0, Math.floor(total / evalEvery) - Math.floor(step / evalEvery));
  return {
    step,
    total,
    fraction: total > 0 ? step / total : 0,
    elapsedMs: last?.elapsedMs ?? 0,
    msPerStep,
    tokensPerSec: median(recent.map((r) => r.tokensPerSec)),
    etaMs: (total - step) * msPerStep + remainingEvals * evalMs,
  };
}

export type RunStatus = 'running' | 'finished' | 'stopped' | 'empty';

/** Finished when the last step is the total; running if the file changed in the last `staleMs`. */
export function runStatus(
  step: number,
  total: number,
  modifiedMs: number | null,
  now: number,
  staleMs = 60_000,
): RunStatus {
  if (step === 0 && modifiedMs === null) return 'empty';
  if (step >= total) return 'finished';
  return modifiedMs !== null && now - modifiedMs < staleMs ? 'running' : 'stopped';
}
