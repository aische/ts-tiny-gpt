/**
 * Run Comparison (issue 904, spec §2.2 "compare training runs and model
 * architectures"): up to eight runs side by side. Overlaid validation and
 * training curves on steps, tokens, training time or FLOPs; a final-metrics
 * table; the configuration keys that differ; and a link to the same-prompt
 * generation comparison (703) with the runs' final checkpoints.
 *
 * Losses are shown in nats per token or bits per byte; bits per byte is the
 * default whenever tokens mean different amounts of text (compare.ts).
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { api, type RunCheckpoints, type ValidationSplit } from '../api';
import { LineChart, type Series, type Slot } from '../charts/LineChart';
import {
  AXES,
  type Axis,
  configDiff,
  defaultUnit,
  duration,
  type LoadedRun,
  parseMetrics,
  type RunConfig,
  runCurves,
  si,
  summarize,
  type Unit,
  ValBytes,
  validationTextKey,
} from '../compare';

interface RunListing {
  run: string;
  config: RunConfig | null;
  hasMetrics: boolean;
  metricsBytes: number;
}

interface Selected {
  run: string;
  slot: Slot;
}

/** A dataset's validation bytes, or why there are none. */
interface DatasetState {
  split: ValidationSplit | null;
  bytes: ValBytes | null;
  error: string | null;
}

const MAX_RUNS = 8;
const POLL_MS = 10_000;
const STORE = 'lab.compare.runs';
const UNITS: Record<Unit, string> = { nats: 'nats per token', bpb: 'bits per byte' };
const fmt = (n: number) => n.toLocaleString('en');

function loadSelection(): Selected[] {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORE) ?? '[]') as Selected[];
    return Array.isArray(parsed) ? parsed.slice(0, MAX_RUNS) : [];
  } catch {
    return [];
  }
}

/** The lowest colour slot no selected run has: a run keeps its colour while others come and go. */
function freeSlot(selected: Selected[]): Slot | null {
  for (let s = 1; s <= MAX_RUNS; s++) if (!selected.some((x) => x.slot === s)) return s as Slot;
  return null;
}

export function RunComparison({
  onCompareGenerations,
}: {
  onCompareGenerations: (paths: string[]) => void;
}) {
  const [listing, setListing] = useState<RunListing[] | null>(null);
  const [checkpoints, setCheckpoints] = useState<RunCheckpoints[]>([]);
  const [selected, setSelected] = useState<Selected[]>(loadSelection);
  const [axis, setAxis] = useState<Axis>('steps');
  const [unitChoice, setUnitChoice] = useState<Unit | null>(null);
  const [allKeys, setAllKeys] = useState(false);
  const [fitLate, setFitLate] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [version, setVersion] = useState(0);
  const metrics = useRef(
    new Map<string, { bytes: number; data: ReturnType<typeof parseMetrics> }>(),
  );
  const datasets = useRef(new Map<string, DatasetState>());
  const loading = useRef(new Set<string>());

  useEffect(() => {
    localStorage.setItem(STORE, JSON.stringify(selected));
  }, [selected]);
  // Forget runs that were deleted.
  useEffect(() => {
    if (listing)
      setSelected((cur) => {
        const kept = cur.filter((x) => listing.some((r) => r.run === x.run));
        return kept.length === cur.length ? cur : kept;
      });
  }, [listing]);

  // The run list (polled, so runs still training keep growing) and the checkpoints.
  useEffect(() => {
    let stop = false;
    const poll = async () => {
      try {
        const [runs, ckpts] = await Promise.all([
          fetch('/api/runs').then((r) => r.json() as Promise<RunListing[]>),
          api.checkpoints(),
        ]);
        if (stop) return;
        setListing(runs.filter((r) => r.hasMetrics && r.config));
        setCheckpoints(ckpts);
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
  }, []);

  // Fetch the metrics of selected runs that are new or have grown, and their datasets.
  useEffect(() => {
    if (!listing) return;
    for (const { run } of selected) {
      const entry = listing.find((r) => r.run === run);
      if (!entry?.config) continue;
      const have = metrics.current.get(run);
      if ((!have || have.bytes !== entry.metricsBytes) && !loading.current.has(run)) {
        loading.current.add(run);
        fetch(`/api/runs/${encodeURIComponent(run)}/metrics.jsonl`)
          .then((r) => r.text())
          .then((text) => {
            metrics.current.set(run, { bytes: entry.metricsBytes, data: parseMetrics(text) });
            setVersion((v) => v + 1);
          })
          .catch((e: Error) => setError(e.message))
          .finally(() => loading.current.delete(run));
      }
      const dir = entry.config.data.dir;
      if (!datasets.current.has(dir)) {
        datasets.current.set(dir, { split: null, bytes: null, error: 'loading…' });
        api
          .validationSplit(dir)
          .then((split) =>
            datasets.current.set(dir, {
              split,
              bytes: new ValBytes(split.val, split.tokenizer),
              error: null,
            }),
          )
          .catch((e: Error) =>
            datasets.current.set(dir, { split: null, bytes: null, error: e.message }),
          )
          .finally(() => setVersion((v) => v + 1));
      }
    }
  }, [listing, selected]);

  const toggle = (run: string) =>
    setSelected((cur) => {
      if (cur.some((x) => x.run === run)) return cur.filter((x) => x.run !== run);
      const slot = freeSlot(cur);
      return slot === null ? cur : [...cur, { run, slot }];
    });

  // biome-ignore lint/correctness/useExhaustiveDependencies: `version` changes when metrics or datasets arrive
  const loaded = useMemo(() => {
    const out: (LoadedRun & { slot: Slot; datasetProblem: string | null })[] = [];
    for (const { run, slot } of selected) {
      const config = listing?.find((r) => r.run === run)?.config;
      const data = metrics.current.get(run)?.data;
      if (!config || !data) continue;
      const ds = datasets.current.get(config.data.dir);
      let datasetProblem: string | null = ds?.error ?? 'loading…';
      let bytes: ValBytes | null = null;
      if (ds?.split) {
        if (ds.split.manifestHash !== config.data.manifestHash)
          datasetProblem = `${config.data.dir} has changed since this run was trained`;
        else {
          bytes = ds.bytes;
          datasetProblem = null;
        }
      }
      out.push({ config, ...data, bytes, slot, datasetProblem });
    }
    return out;
  }, [selected, listing, version]);

  const configs = loaded.map((r) => r.config);
  const choice = defaultUnit(configs);
  const unit = unitChoice ?? choice.unit;
  // A new selection may change the default; an explicit choice lasts until then.
  const choiceKey = `${choice.unit}:${configs.map((c) => c.run).join(',')}`;
  // biome-ignore lint/correctness/useExhaustiveDependencies: reset when the set of runs changes
  useEffect(() => setUnitChoice(null), [choiceKey]);

  const charts = useMemo(() => {
    const val: Series[] = [];
    const train: Series[] = [];
    let xMax = 1;
    for (const r of loaded) {
      const c = runCurves(r, axis, unit);
      xMax = Math.max(xMax, ...c.val.map((p) => p.x), ...c.train.map((p) => p.x));
      val.push({
        name: r.config.run,
        points: c.val,
        slot: r.slot,
        style: c.val.length <= 40 ? 'dots' : 'line',
      });
      train.push({ name: r.config.run, points: c.train, slot: r.slot });
    }
    return { val, train, xMax };
  }, [loaded, axis, unit]);

  const summaries = loaded.map((r) => ({
    ...summarize(r),
    slot: r.slot,
    problem: r.datasetProblem,
  }));
  const diff = configDiff(configs);
  const rows = allKeys ? diff : diff.filter((d) => d.differs);

  // Notes that keep the numbers honest.
  const textGroups = new Map<string, string[]>();
  for (const r of loaded) {
    const split = datasets.current.get(r.config.data.dir)?.split;
    if (!split) continue;
    const key = validationTextKey(split.manifest);
    textGroups.set(key, [...(textGroups.get(key) ?? []), r.config.run]);
  }
  const noBytes = summaries.filter((s) => s.problem && s.problem !== 'loading…');
  // A full-split evaluation leaves out at most the last T − 1 tokens (whole windows only).
  const partial = summaries.filter((s) => {
    const c = loaded.find((r) => r.config.run === s.run)?.config;
    return !!(s.last && c && s.last.valTokens + c.train.seqLen < c.data.valTokens);
  });

  const finalPaths = loaded
    .map((r) => {
      const c = checkpoints.find((x) => x.run === r.config.run);
      if (!c) return null;
      const latest = c.checkpoints.find((k) => k.name === c.latest) ?? c.checkpoints.at(-1);
      return latest?.path ?? null;
    })
    .filter((p): p is string => p !== null);

  const ax = AXES[axis];
  const yFormat = (v: number) => v.toFixed(unit === 'bpb' ? 3 : 2);
  const yTick = (v: number) => v.toFixed(2);
  const yFrom = fitLate ? 0.1 * charts.xMax : Number.NEGATIVE_INFINITY;
  const xLabel = (v: number) =>
    axis === 'steps' ? `step ${fmt(v)}` : axis === 'time' ? duration(v) : `${si(v)} ${ax.label}`;
  const loss = (v: number | null | undefined) => (v === null || v === undefined ? '–' : yFormat(v));

  return (
    <section>
      <h1>Run Comparison</h1>
      <p className="muted">
        Training runs from <code>runs/</code> side by side: their curves on a common axis, final
        metrics, and the settings that differ. Choose up to {MAX_RUNS}.
      </p>
      {error && <p className="error">{error}</p>}
      {listing && listing.length === 0 && (
        <p className="muted">
          No runs yet. Start one with{' '}
          <code>pnpm train --data data/prepared/&lt;dataset&gt; --run &lt;name&gt;</code>.
        </p>
      )}
      <fieldset className="chips run-chips" aria-label="Runs">
        {listing?.map((r) => {
          const sel = selected.find((x) => x.run === r.run);
          const full = !sel && selected.length >= MAX_RUNS;
          return (
            <button
              key={r.run}
              type="button"
              className={`chip${sel ? ` selected slot-${sel.slot}` : ''}`}
              aria-pressed={!!sel}
              disabled={full}
              title={full ? `At most ${MAX_RUNS} runs` : undefined}
              onClick={() => toggle(r.run)}
            >
              {sel && <span className="swatch" />} {r.run}
            </button>
          );
        })}
      </fieldset>

      {loaded.length > 0 && (
        <>
          <div className="row controls-row">
            <div className="tabs" role="tablist" aria-label="x-axis">
              <span className="muted">x-axis</span>
              {(Object.keys(AXES) as Axis[]).map((a) => (
                <button
                  key={a}
                  type="button"
                  role="tab"
                  aria-selected={a === axis}
                  className={a === axis ? 'tab active' : 'tab'}
                  onClick={() => setAxis(a)}
                >
                  {AXES[a].label}
                </button>
              ))}
            </div>
            <div className="tabs" role="tablist" aria-label="Loss unit">
              <span className="muted">loss in</span>
              {(Object.keys(UNITS) as Unit[]).map((u) => (
                <button
                  key={u}
                  type="button"
                  role="tab"
                  aria-selected={u === unit}
                  className={u === unit ? 'tab active' : 'tab'}
                  onClick={() => setUnitChoice(u)}
                >
                  {UNITS[u]}
                  {u === choice.unit && choice.reason ? ' (default)' : ''}
                </button>
              ))}
            </div>
            <button
              type="button"
              disabled={finalPaths.length === 0}
              onClick={() => onCompareGenerations(finalPaths.slice(0, 3))}
              title="Open Text Generation with the final checkpoints side by side (same prompt and seed)"
            >
              Compare generations{finalPaths.length > 3 ? ' (first 3 runs)' : ''}
            </button>
          </div>

          {choice.reason && (
            <div className="note" role="note">
              <strong>
                {unit === 'bpb' ? 'Why bits per byte: ' : 'Loss per token is not comparable here: '}
              </strong>
              {choice.reason}
            </div>
          )}
          {textGroups.size > 1 && (
            <div className="note warn" role="note">
              <strong>Different validation text. </strong>
              These runs were validated on different text (
              {[...textGroups.values()].map((g) => g.join(', ')).join(' · ')}), so no unit makes
              their losses directly comparable: a lower loss may only mean easier text.
            </div>
          )}
          {unit === 'bpb' && noBytes.length > 0 && (
            <div className="note warn" role="note">
              <strong>No bits per byte for </strong>
              {noBytes.map((s) => `${s.run} (${s.problem})`).join('; ')}: they are left out of the
              charts. Prepare the dataset again or compare in nats per token.
            </div>
          )}

          <div className="columns charts">
            <div className="card">
              <LineChart
                title={`Validation loss (${UNITS[unit]})`}
                series={charts.val}
                xMax={charts.xMax}
                yFormat={yTick}
                yTooltip={yFormat}
                yFrom={yFrom}
                xFormat={ax.tick}
                xLabel={xLabel}
              />
            </div>
            <div className="card">
              <LineChart
                title={`Training loss, mean of 25 steps (${UNITS[unit]}${unit === 'bpb' ? ', approximate' : ''})`}
                series={charts.train}
                xMax={charts.xMax}
                yFormat={yTick}
                yTooltip={yFormat}
                yFrom={yFrom}
                xFormat={ax.tick}
                xLabel={xLabel}
              />
            </div>
          </div>
          <label className="small">
            <input
              type="checkbox"
              checked={fitLate}
              onChange={(e) => setFitLate(e.target.checked)}
            />{' '}
            fit the y-axis to the last 90% of the x-axis (the first evaluations, of the untrained
            models, lie above it)
          </label>
          <p className="muted small">
            x-axis: {ax.label}
            {axis === 'time' &&
              ' (training time from metrics.jsonl; it depends on the machine and what else was running)'}
            {axis === 'flops' && ' (estimated: 3 × forward FLOPs per token, see estimateFlops)'}.
            Validation points are the evaluations made during training
            {partial.length > 0 &&
              `; ${partial.map((s) => s.run).join(', ')} evaluated only the first ${[...new Set(partial.map((s) => fmt(s.last?.valTokens ?? 0)))].join(' / ')} validation tokens, not the whole split`}
            .
            {unit === 'bpb' &&
              ' Training loss in bits per byte is converted with the validation text’s bytes per token, so it is approximate.'}
          </p>

          <div className="card">
            <h2>Final metrics</h2>
            <div className="scroll-x">
              <table>
                <thead>
                  <tr>
                    <th>run</th>
                    <th>status</th>
                    <th className="num">vocab</th>
                    <th className="num">params</th>
                    <th className="num">tokens</th>
                    <th className="num">training time</th>
                    <th className="num">tokens/s</th>
                    <th className="num">FLOPs</th>
                    <th className="num">val loss (last)</th>
                    <th className="num">best (step)</th>
                    <th className="num">bytes/token</th>
                  </tr>
                </thead>
                <tbody>
                  {summaries.map((s) => (
                    <tr key={s.run}>
                      <td>
                        <span className={`swatch slot-${s.slot}`} /> {s.run}
                      </td>
                      <td>
                        {s.finished ? 'finished' : `step ${fmt(s.steps)} of ${fmt(s.totalSteps)}`}
                      </td>
                      <td className="num">{fmt(s.vocab)}</td>
                      <td className="num">{fmt(s.params)}</td>
                      <td className="num">{si(s.tokensSeen)}</td>
                      <td className="num">{duration(s.trainingSeconds)}</td>
                      <td className="num">{fmt(Math.round(s.tokensPerSec))}</td>
                      <td className="num">{si(s.flops)}</td>
                      <td className="num">{loss(unit === 'bpb' ? s.last?.bpb : s.last?.nats)}</td>
                      <td className="num">
                        {s.best
                          ? `${loss(unit === 'bpb' ? s.best.bpb : s.best.nats)} (${fmt(s.best.step)})`
                          : '–'}
                      </td>
                      <td className="num">{s.bytesPerToken?.toFixed(2) ?? '–'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="muted small">
              Losses in {UNITS[unit]}, from the last evaluation during training. Tokens per second
              is tokens trained on divided by training time.
            </p>
          </div>

          <div className="card">
            <h2>Configuration</h2>
            <label className="small">
              <input
                type="checkbox"
                checked={allKeys}
                onChange={(e) => setAllKeys(e.target.checked)}
              />{' '}
              show settings that are the same in every run
            </label>
            {rows.length === 0 ? (
              <p className="muted">
                {loaded.length < 2
                  ? 'Choose a second run to compare.'
                  : 'All settings are the same.'}
              </p>
            ) : (
              <div className="scroll-x">
                <table className="config-diff">
                  <thead>
                    <tr>
                      <th>setting</th>
                      {loaded.map((r) => (
                        <th key={r.config.run}>
                          <span className={`swatch slot-${r.slot}`} /> {r.config.run}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((d) => (
                      <tr key={d.key} className={d.differs ? 'differs' : undefined}>
                        <th scope="row">{d.key}</th>
                        {d.values.map((v, i) => (
                          // biome-ignore lint/suspicious/noArrayIndexKey: one cell per selected run, in order
                          <td key={i}>{v}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
      {listing && listing.length > 0 && loaded.length === 0 && selected.length === 0 && (
        <p className="muted">Choose runs above.</p>
      )}
    </section>
  );
}
