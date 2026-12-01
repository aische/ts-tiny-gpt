/**
 * Training Dashboard (spec §11): a run's configuration, progress and live
 * loss curves, and its checkpoints. Read-only: training is started and
 * stopped with `pnpm train`; this view follows runs/<run>/metrics.jsonl by
 * fetching only the bytes appended since the last poll.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { api, type RunCheckpoints } from '../api';
import { LineChart, type Series } from '../charts/LineChart';
import { MetricsFeed, movingAverage, progress, runStatus } from '../metrics';

interface RunListing {
  run: string;
  // biome-ignore lint/suspicious/noExplicitAny: config.json is shown as written by scripts/train.ts
  config: any;
  hasMetrics: boolean;
  metricsBytes: number;
  metricsModifiedMs: number | null;
}

const POLL_MS = 2000;
const duration = (ms: number) => {
  const s = Math.round(ms / 1000);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h > 0
    ? `${h} h ${String(m).padStart(2, '0')} min`
    : m > 0
      ? `${m} min ${String(s % 60).padStart(2, '0')} s`
      : `${s} s`;
};
const fmt = (n: number) => n.toLocaleString('en');

export function TrainingDashboard({
  onOpen,
}: {
  onOpen: (path: string, section: 'generate' | 'model') => void;
}) {
  const [checkpointRuns, setCheckpointRuns] = useState<RunCheckpoints[] | null>(null);
  const [listing, setListing] = useState<RunListing[] | null>(null);
  const [run, setRun] = useState('');
  const [version, setVersion] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(Date.now());
  const feed = useRef(new MetricsFeed());

  // Poll the run list; fetch new metrics bytes for the selected run.
  useEffect(() => {
    let stop = false;
    feed.current = new MetricsFeed();
    setVersion((v) => v + 1);
    const poll = async () => {
      try {
        const [runs, ckpts] = await Promise.all([
          fetch('/api/runs').then((r) => r.json() as Promise<RunListing[]>),
          api.checkpoints(), // a running training adds checkpoints
        ]);
        if (stop) return;
        setCheckpointRuns(ckpts);
        setListing(runs);
        setNow(Date.now());
        const chosen =
          run ||
          (runs
            .filter((r) => r.hasMetrics)
            .sort((a, b) => (b.metricsModifiedMs ?? 0) - (a.metricsModifiedMs ?? 0))[0]?.run ??
            '');
        if (!run && chosen) {
          setRun(chosen);
          return;
        }
        const entry = runs.find((r) => r.run === run);
        if (!entry?.hasMetrics) return;
        if (entry.metricsBytes < feed.current.bytes) feed.current = new MetricsFeed(); // file rewritten (--force, resume)
        if (entry.metricsBytes > feed.current.bytes) {
          const res = await fetch(`/api/runs/${run}/metrics.jsonl?from=${feed.current.bytes}`);
          const bytes = new Uint8Array(await res.arrayBuffer());
          if (stop) return;
          if (feed.current.push(bytes) > 0) setVersion((v) => v + 1);
        }
      } catch (e) {
        if (!stop) setError((e as Error).message);
      }
    };
    void poll();
    const timer = setInterval(poll, POLL_MS);
    return () => {
      stop = true;
      clearInterval(timer);
    };
  }, [run]);

  const entry = listing?.find((r) => r.run === run);
  const config = entry?.config;
  const total: number = config?.train?.steps ?? 0;
  const evalEvery: number = config?.train?.evalEvery ?? 1;
  const { train, eval: evals } = feed.current;
  // biome-ignore lint/correctness/useExhaustiveDependencies: `version` changes when the feed gains records
  const charts = useMemo(() => {
    const step = (key: 'trainLoss' | 'lr' | 'gradNorm' | 'tokensPerSec') =>
      train.map((r) => ({ x: r.step, y: r[key] }));
    const raw = step('trainLoss');
    const val = evals.map((e) => ({ x: e.step, y: e.valLoss }));
    const best = val.reduce<{ x: number; y: number } | null>(
      (b, p) => (!b || p.y < b.y ? p : b),
      null,
    );
    const loss: Series[] = [
      { name: 'training (raw)', points: raw, slot: 1, style: 'faint', quiet: true },
      { name: 'training (mean of 25 steps)', points: movingAverage(raw, 25), slot: 1 },
      { name: 'validation', points: val, slot: 2, style: 'dots' },
    ];
    return {
      loss,
      best,
      lr: step('lr'),
      grad: step('gradNorm'),
      speed: movingAverage(step('tokensPerSec'), 10),
    };
  }, [train, evals, version]);
  const p = progress(train, evals, total, evalEvery);
  const status = runStatus(p.step, total, entry?.metricsModifiedMs ?? null, now);
  const checkpoints = checkpointRuns?.find((r) => r.run === run)?.checkpoints ?? [];
  const xMax = Math.max(total, p.step, 1);

  return (
    <section>
      <h1>Training Dashboard</h1>
      <p className="muted">
        Follows <code>runs/&lt;run&gt;/metrics.jsonl</code> while <code>pnpm train</code> writes it
        (checked every {POLL_MS / 1000} s). Training is started and stopped from the terminal.
      </p>
      {error && <p className="error">{error}</p>}
      {listing && listing.length === 0 && (
        <p className="muted">
          No runs yet. Start one with{' '}
          <code>pnpm train --data data/prepared/&lt;dataset&gt; --run &lt;name&gt;</code>.
        </p>
      )}
      {listing && listing.length > 0 && (
        <div className="row controls-row">
          <label>
            run{' '}
            <select value={run} onChange={(e) => setRun(e.target.value)}>
              {listing.map((r) => (
                <option key={r.run} value={r.run}>
                  {r.run}
                </option>
              ))}
            </select>
          </label>
          {entry && <span className={`status-pill ${status}`}>{status}</span>}
        </div>
      )}
      {config && (
        <>
          <div className="card">
            <div className="progress-head">
              <strong>
                step {fmt(p.step)} of {fmt(total)}
              </strong>
              <span className="muted">
                {(100 * p.fraction).toFixed(1)}% · training time {duration(p.elapsedMs)} ·{' '}
                {(p.msPerStep / 1000).toFixed(2)} s/step · {fmt(Math.round(p.tokensPerSec))}{' '}
                tokens/s
                {status === 'running' && ` · about ${duration(p.etaMs)} left`}
              </span>
            </div>
            <div
              className="progress"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={total}
              aria-valuenow={p.step}
            >
              <div className="progress-bar" style={{ width: `${100 * p.fraction}%` }} />
            </div>
            <div className="stats">
              <div className="stat small-stat">
                <div className="stat-label">training loss (last 25)</div>
                <div className="stat-value">
                  {charts.loss[1]?.points.at(-1)?.y.toFixed(3) ?? '–'}
                </div>
              </div>
              <div className="stat small-stat">
                <div className="stat-label">validation loss (last)</div>
                <div className="stat-value">{evals.at(-1)?.valLoss.toFixed(3) ?? '–'}</div>
              </div>
              <div className="stat small-stat">
                <div className="stat-label">best validation</div>
                <div className="stat-value">
                  {charts.best ? `${charts.best.y.toFixed(3)} @ ${fmt(charts.best.x)}` : '–'}
                </div>
              </div>
              <div className="stat small-stat">
                <div className="stat-label">learning rate</div>
                <div className="stat-value">{train.at(-1)?.lr.toExponential(2) ?? '–'}</div>
              </div>
            </div>
          </div>
          <div className="columns charts">
            <div className="card">
              <LineChart
                title="Loss (nats per token)"
                series={charts.loss}
                xMax={xMax}
                yFormat={(v) => v.toFixed(2)}
              />
            </div>
            <div className="card">
              <LineChart
                title="Learning rate"
                series={[{ name: 'learning rate', points: charts.lr, slot: 1 }]}
                xMax={xMax}
                yFormat={(v) => v.toExponential(1)}
              />
            </div>
            <div className="card">
              <LineChart
                title="Gradient norm (before clipping)"
                series={[{ name: 'gradient norm', points: charts.grad, slot: 1 }]}
                xMax={xMax}
                yFormat={(v) => v.toFixed(2)}
                {...(config.train?.gradClip > 0
                  ? {
                      references: [
                        { y: config.train.gradClip, label: `clip at ${config.train.gradClip}` },
                      ],
                    }
                  : {})}
              />
            </div>
            <div className="card">
              <LineChart
                title="Speed (tokens per second, mean of 10 steps)"
                series={[{ name: 'tokens/s', points: charts.speed, slot: 1 }]}
                xMax={xMax}
                yFormat={(v) => fmt(Math.round(v))}
              />
            </div>
          </div>
          <div className="columns">
            <div className="card">
              <h2>Configuration</h2>
              <table>
                <tbody>
                  <tr>
                    <th scope="row">model</th>
                    <td>
                      {config.model?.preset} · {fmt(config.model?.params ?? 0)} parameters ·{' '}
                      {config.model?.config?.nLayer} layers × {config.model?.config?.nHead} heads ·
                      d {config.model?.config?.dModel} · vocab{' '}
                      {fmt(config.model?.config?.vocabSize ?? 0)}
                    </td>
                  </tr>
                  <tr>
                    <th scope="row">dataset</th>
                    <td>
                      <code>{config.data?.dir}</code> · {fmt(config.data?.trainTokens ?? 0)}{' '}
                      training / {fmt(config.data?.valTokens ?? 0)} validation tokens
                    </td>
                  </tr>
                  {Object.entries(config.train ?? {}).map(([k, v]) => (
                    <tr key={k}>
                      <th scope="row">{k}</th>
                      <td>{String(v)}</td>
                    </tr>
                  ))}
                  <tr>
                    <th scope="row">started</th>
                    <td>
                      {config.createdAt} · git {String(config.git?.sha ?? '').slice(0, 8)}
                      {config.git?.dirty ? ' (uncommitted changes)' : ''} ·{' '}
                      {config.runtime?.backend ?? ''}
                    </td>
                  </tr>
                  {(config.resumes ?? []).map((r: { at: string; step: number }) => (
                    <tr key={r.at}>
                      <th scope="row">resumed</th>
                      <td>
                        at step {fmt(r.step)} on {r.at}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="card">
              <h2>Checkpoints</h2>
              {checkpoints.length === 0 ? (
                <p className="muted">None yet.</p>
              ) : (
                <table>
                  <thead>
                    <tr>
                      <th>checkpoint</th>
                      <th className="num">step</th>
                      <th className="num">val loss</th>
                      <th className="num">size</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {checkpoints.map((c) => (
                      <tr key={c.path}>
                        <td>
                          <code>{c.name}</code>
                        </td>
                        <td className="num">{c.step === null ? '–' : fmt(c.step)}</td>
                        <td className="num">{c.valLoss === null ? '–' : c.valLoss.toFixed(3)}</td>
                        <td className="num">
                          {c.bytes ? `${(c.bytes / 2 ** 20).toFixed(1)} MB` : '–'}
                        </td>
                        <td className="actions">
                          <button
                            type="button"
                            className="link"
                            onClick={() => onOpen(c.path, 'generate')}
                          >
                            Generate
                          </button>{' '}
                          <button
                            type="button"
                            className="link"
                            onClick={() => onOpen(c.path, 'model')}
                          >
                            Explore
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
