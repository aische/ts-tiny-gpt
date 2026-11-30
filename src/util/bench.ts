/** Timing statistics for a benchmarked function, in milliseconds. */
export interface BenchResult {
  name: string;
  iters: number;
  meanMs: number;
  minMs: number;
  maxMs: number;
  p50Ms: number;
  p90Ms: number;
}

export interface BenchOptions {
  /** Untimed runs first, so the JIT has compiled the code. Default 3. */
  warmup?: number;
  /** Timed runs. Default 10. */
  iters?: number;
}

/**
 * Time a synchronous function. Uses `performance.now()`, which exists in both
 * Node and browsers, so this stays usable from the browser UI.
 */
export function bench(name: string, fn: () => void, options: BenchOptions = {}): BenchResult {
  const { warmup = 3, iters = 10 } = options;
  if (!Number.isInteger(iters) || iters < 1)
    throw new RangeError(`iters must be >= 1, got ${iters}`);
  for (let i = 0; i < warmup; i++) fn();

  const times: number[] = [];
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    fn();
    times.push(performance.now() - t0);
  }
  times.sort((x, y) => x - y);

  // Nearest-rank percentile on the sorted times.
  const pct = (p: number) => times[Math.max(0, Math.ceil(p * iters) - 1)] as number;
  return {
    name,
    iters,
    meanMs: times.reduce((s, t) => s + t, 0) / iters,
    minMs: times[0] as number,
    maxMs: times[iters - 1] as number,
    p50Ms: pct(0.5),
    p90Ms: pct(0.9),
  };
}

/** One-line summary, e.g. `matmul 128x128: mean 1.23 ms (min 1.10, p50 1.20, p90 1.40, n=10)`. */
export function formatBench(r: BenchResult): string {
  const f = (ms: number) => ms.toFixed(ms < 10 ? 3 : 1);
  return `${r.name}: mean ${f(r.meanMs)} ms (min ${f(r.minMs)}, p50 ${f(r.p50Ms)}, p90 ${f(r.p90Ms)}, n=${r.iters})`;
}
