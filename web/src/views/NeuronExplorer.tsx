/**
 * Neuron Explorer (spec §9.3, §11): browse a neuron sweep (705) without
 * recomputing it, probe a neuron live on any text, compare layers, and run
 * concept tests with their uncertainty. Also browses a sparse autoencoder's
 * features (901), swept the same way, with the neurons each one writes to.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import type { StatName } from '../../../src/interp/neuron-store';
import type { ConceptScore } from '../../../src/interp/neurons';
import { mostActive, neuronValues } from '../../../src/interp/neurons';
import { api, type ExperimentRecord, type LoadedSweep } from '../api';
import { css, RAMPS, useDark } from '../charts/colors';
import { Histogram } from '../charts/Histogram';
import { modelClient } from '../lab';
import { parseNeuron } from '../neuron-ref';
import type { ModelInfo } from '../worker/service';

const show = (t: string) => JSON.stringify(t).slice(1, -1);
const fmt = (n: number, d = 3) => n.toFixed(d);
const STAT_LABELS: [StatName, string][] = [
  ['max', 'max activation'],
  ['fracPositive', 'fraction of tokens > 0'],
  ['mean', 'mean activation'],
  ['std', 'standard deviation'],
];

function NeuronGrid({
  values,
  selected,
  onSelect,
  label,
  unit,
}: {
  values: Float32Array;
  selected: number;
  onSelect: (n: number) => void;
  label: string;
  unit: string;
}) {
  const many = values.length > 1024;
  const cols = many ? 64 : 32;
  const rows = Math.ceil(values.length / cols);
  const cell = many ? 10 : 15;
  const dark = useDark();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [lo, hi] = useMemo(() => {
    let a = Number.POSITIVE_INFINITY;
    let b = Number.NEGATIVE_INFINITY;
    for (const v of values) {
      a = Math.min(a, v);
      b = Math.max(b, v);
    }
    return [a, b];
  }, [values]);
  useEffect(() => {
    const c = canvas.current;
    const ctx = c?.getContext('2d');
    if (!c || !ctx) return;
    const ratio = window.devicePixelRatio || 1;
    c.width = cols * cell * ratio;
    c.height = rows * cell * ratio;
    ctx.scale(ratio, ratio);
    const ramp = RAMPS[dark ? 'dark' : 'light'].sequential;
    values.forEach((v, n) => {
      ctx.fillStyle = css(ramp((v - lo) / (hi - lo || 1)));
      ctx.fillRect((n % cols) * cell, Math.floor(n / cols) * cell, cell - 1, cell - 1);
    });
    ctx.strokeStyle = dark ? '#efefef' : '#191919';
    ctx.lineWidth = 2;
    ctx.strokeRect(
      (selected % cols) * cell,
      Math.floor(selected / cols) * cell,
      cell - 1,
      cell - 1,
    );
  }, [values, selected, dark, lo, hi, rows, cols, cell]);
  const at = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const n =
      Math.floor((e.clientY - rect.top) / cell) * cols + Math.floor((e.clientX - rect.left) / cell);
    return n >= 0 && n < values.length ? n : null;
  };
  return (
    <div>
      <canvas
        ref={canvas}
        className="neuron-grid"
        style={{ width: cols * cell, height: rows * cell }}
        role="img"
        aria-label={`${unit}s coloured by ${label}`}
        onMouseMove={(e) => setHover(at(e))}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => {
          const n = at(e);
          if (n !== null) onSelect(n);
        }}
      />
      <div className="readout">
        {hover !== null
          ? `${unit} ${hover}: ${label} ${fmt(values[hover] as number)}`
          : `${label}: ${fmt(lo)} … ${fmt(hi)} · click a ${unit}`}
      </div>
    </div>
  );
}

/** Text with each token's background shaded by an activation (0 … max). */
function Shaded({
  tokens,
  values,
  max,
  inline = false,
}: {
  tokens: string[];
  values: number[];
  max: number;
  /** Show line breaks as ↵ so the text stays on one line. */
  inline?: boolean;
}) {
  const dark = useDark();
  const ramp = RAMPS[dark ? 'dark' : 'light'].sequential;
  return (
    <span className="shaded">
      {tokens.map((t, i) => {
        const v = values[i] ?? 0;
        const strength = Math.max(0, Math.min(1, v / (max || 1)));
        return (
          <span
            // biome-ignore lint/suspicious/noArrayIndexKey: tokens are positions
            key={i}
            className="shade"
            title={`${show(t)}: ${fmt(v)}`}
            style={
              strength > 0.05
                ? {
                    background: css(ramp(strength)),
                    color: strength > 0.55 ? (dark ? '#191919' : '#ffffff') : undefined,
                  }
                : undefined
            }
          >
            {inline ? t.replace(/\n/g, '↵') : t}
          </span>
        );
      })}
    </span>
  );
}

function NeuronPage({
  data,
  layer,
  neuron,
  onAblate,
  onOpenNeuron,
}: {
  data: LoadedSweep;
  layer: number;
  neuron: number;
  onAblate: () => void;
  /** For a feature: show one of the neurons it writes to (null when no neuron sweep exists). */
  onOpenNeuron: ((layer: number, neuron: number) => void) | null;
}) {
  const feature = data.kind === 'features';
  const decoderTop = (data.sweep.meta.source?.decoderTop as [number, number][][] | undefined)?.[
    neuron
  ];
  const { sweep, tokens, tokenizer } = data;
  const stats = sweep.stats(layer, neuron);
  const hist = sweep.histogram(layer, neuron);
  const [lo, hi] = sweep.meta.range;
  const top = sweep.top(layer, neuron);
  const ranks = sweep.tokenRanks(layer, neuron);
  const decode = (id: number) => tokenizer.decode([id]);
  return (
    <div className="card">
      <div className="gen-head">
        <h2>
          {feature
            ? `Feature ${neuron} (SAE on layer ${layer})`
            : `Layer ${layer}, neuron ${neuron}`}
        </h2>
        {!feature && (
          <button type="button" onClick={onAblate}>
            Ablate in the Experiment Lab
          </button>
        )}
      </div>
      {feature && decoderTop && (
        <p>
          Writes mostly to neurons{' '}
          {decoderTop.map(([n, w]) => (
            <span key={n}>
              {onOpenNeuron ? (
                <button type="button" className="link" onClick={() => onOpenNeuron(layer, n)}>
                  L{layer}N{n}
                </button>
              ) : (
                `L${layer}N${n}`
              )}{' '}
              <span className="muted small">({w.toFixed(2)})</span>{' '}
            </span>
          ))}
          <span className="muted small">
            — the largest entries of its unit-length decoder direction.
          </span>
        </p>
      )}
      <div className="stats">
        {[
          ['max', fmt(stats.max)],
          ['mean', fmt(stats.mean, 4)],
          ['std', fmt(stats.std)],
          ['> 0 on', `${(100 * stats.fracPositive).toFixed(1)}% of tokens`],
          ['tokens', stats.count.toLocaleString('en')],
        ].map(([k, v]) => (
          <div key={k} className="stat small-stat">
            <div className="stat-label">{k}</div>
            <div className="stat-value">{v}</div>
          </div>
        ))}
      </div>
      <div className="columns">
        <div>
          <h3>Activation distribution</h3>
          <Histogram
            counts={hist.slice(1, -1)}
            log
            min={lo}
            max={hi}
            label={`Activations of ${feature ? 'feature' : `layer ${layer} neuron`} ${neuron}`}
          />
          <p className="muted small">
            {hist[0]} below {lo} · {hist.at(-1)} above {hi} · over{' '}
            {sweep.meta.tokens.toLocaleString('en')} {data.split} tokens
          </p>
        </div>
        <div>
          <h3>Tokens by mean activation</h3>
          <p className="muted small">Tokens seen at least {sweep.meta.rankMinCount} times.</p>
          <div className="columns tight">
            {(['top', 'bottom'] as const).map((which) => (
              <table key={which}>
                <thead>
                  <tr>
                    <th>{which === 'top' ? 'highest' : 'lowest'}</th>
                    <th className="num">mean</th>
                    <th className="num">n</th>
                  </tr>
                </thead>
                <tbody>
                  {ranks[which].slice(0, 10).map((r) => (
                    <tr key={r.token}>
                      <td>
                        <code>{show(decode(r.token))}</code>
                      </td>
                      <td className="num">{fmt(r.mean)}</td>
                      <td className="num">{r.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ))}
          </div>
        </div>
      </div>
      <h3>Top {top.length} examples</h3>
      <p className="muted small">
        The activating token is shaded by its activation; the text around it shows where it
        occurred.
      </p>
      <ol className="contexts">
        {top.map(({ value, position }) => {
          const start = Math.max(0, position - 14);
          const ids = Array.from(tokens.subarray(start, Math.min(tokens.length, position + 5)));
          const strings = ids.map(decode);
          const values = ids.map((_, j) => (start + j === position ? value : 0));
          return (
            <li key={position}>
              <span className="ctx-value">{fmt(value, 2)}</span>
              <Shaded tokens={strings} values={values} max={stats.max} inline />
            </li>
          );
        })}
      </ol>
    </div>
  );
}

function Probe({ layer, neuron, max }: { layer: number; neuron: number; max: number }) {
  const [text, setText] = useState(
    'TRANIO:\nGood morrow, Gremio; and Lucentio too.\n\nROMEO:\nBut soft!',
  );
  const [submitted, setSubmitted] = useState(text);
  const [result, setResult] = useState<{
    tokens: string[];
    values: number[];
    layers: ReturnType<typeof mostActive>;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let current = true;
    setError(null);
    modelClient
      .call('record', [[submitted], { sites: [{ regex: 'mlp\\.hook_post$' }] }])
      .then((r) => {
        if (!current) return;
        const record = r.records.find((x) => x.layer === layer);
        if (!record) throw new Error(`layer ${layer} not recorded`);
        setResult({
          tokens: r.inputs[0]?.tokenStrings ?? [],
          values: neuronValues(record, neuron),
          layers: mostActive(r.records, 5),
        });
      })
      .catch((e: Error) => current && setError(e.message));
    return () => {
      current = false;
    };
  }, [submitted, layer, neuron]);
  const peak = result ? Math.max(max, ...result.values) : max;
  return (
    <div className="card">
      <h2>Live probe</h2>
      <p className="muted">
        This neuron's activation on every token of your text (computed now by the loaded model).
      </p>
      <form
        className="row"
        onSubmit={(e) => {
          e.preventDefault();
          setSubmitted(text);
        }}
      >
        <textarea
          className="prompt"
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={3}
          aria-label="Probe text"
        />
        <button type="submit">Probe</button>
      </form>
      {error && <p className="error">{error}</p>}
      {result && (
        <>
          <div className="output probe-output">
            <Shaded tokens={result.tokens} values={result.values} max={peak} />
          </div>
          <details>
            <summary>Values per token</summary>
            <table className="probe-values">
              <tbody>
                {result.tokens.map((t, i) => (
                  // biome-ignore lint/suspicious/noArrayIndexKey: tokens are positions
                  <tr key={i}>
                    <td>{i}</td>
                    <td>
                      <code>{show(t)}</code>
                    </td>
                    <td className="num">{fmt(result.values[i] as number, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
          <h3>Most active neurons in each layer for this text</h3>
          <table>
            <tbody>
              {result.layers.map((l) => (
                <tr key={l.layer}>
                  <th scope="row">layer {l.layer}</th>
                  {l.neurons.map((n) => (
                    <td key={n.neuron}>
                      N{n.neuron}{' '}
                      <span className="muted">
                        {fmt(n.max, 2)} at “{show(result.tokens[n.position] ?? '')}”
                      </span>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  );
}

function ConceptTest({ layer, neuron }: { layer: number; neuron: number }) {
  const [positives, setPositives] = useState(
    'TRANIO:\nGREMIO:\nLUCENTIO:\nHORTENSIO:\nBAPTISTA:\nBIONDELLO:',
  );
  const [negatives, setNegatives] = useState(
    'ROMEO:\nJULIET:\nMENENIUS:\nGLOUCESTER:\nISABELLA:\nANTONIO:',
  );
  const [statistic, setStatistic] = useState<'max' | 'mean'>('max');
  const [result, setResult] = useState<ConceptScore | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const lines = (s: string) =>
    s
      .split('\n')
      .map((x) => x.trim())
      .filter(Boolean);
  const run = () => {
    setError(null);
    setRunning(true);
    modelClient
      .call('conceptScore', [
        layer,
        neuron,
        lines(positives),
        lines(negatives),
        { statistic, permutations: 5000 },
      ])
      .then(setResult, (e: Error) => setError(e.message))
      .finally(() => setRunning(false));
  };
  return (
    <div className="card">
      <h2>Concept test</h2>
      <p className="muted">
        Does this neuron respond more to one group of texts than the other? One text per line. Each
        text gets one score (its maximum or mean activation); the groups are compared with an effect
        size, a permutation test and a bootstrap interval.
      </p>
      <div className="columns">
        <label className="stacked">
          Group A (the concept)
          <textarea value={positives} onChange={(e) => setPositives(e.target.value)} rows={6} />
        </label>
        <label className="stacked">
          Group B (comparison)
          <textarea value={negatives} onChange={(e) => setNegatives(e.target.value)} rows={6} />
        </label>
      </div>
      <div className="row">
        <label>
          score per text{' '}
          <select
            value={statistic}
            onChange={(e) => setStatistic(e.target.value as 'max' | 'mean')}
          >
            <option value="max">max activation</option>
            <option value="mean">mean activation</option>
          </select>
        </label>
        <button type="button" onClick={run} disabled={running}>
          {running ? 'Testing…' : 'Run test'}
        </button>
      </div>
      {error && <p className="error">{error}</p>}
      {result && (
        <table className="concept">
          <tbody>
            <tr>
              <th scope="row">group A</th>
              <td>
                n = {result.positive.n} · mean {fmt(result.positive.mean)} ±{' '}
                {fmt(result.positive.sd)} (sd)
              </td>
            </tr>
            <tr>
              <th scope="row">group B</th>
              <td>
                n = {result.negative.n} · mean {fmt(result.negative.mean)} ±{' '}
                {fmt(result.negative.sd)} (sd)
              </td>
            </tr>
            <tr>
              <th scope="row">difference A − B</th>
              <td>
                {fmt(result.difference)} · 95% bootstrap interval [{fmt(result.ci95[0])},{' '}
                {fmt(result.ci95[1])}]
              </td>
            </tr>
            <tr>
              <th scope="row">effect size</th>
              <td>Cohen's d = {fmt(result.effectSize, 2)}</td>
            </tr>
            <tr>
              <th scope="row">permutation test</th>
              <td>
                p = {result.pValue.toPrecision(2)} ({result.permutations.toLocaleString('en')}{' '}
                relabellings)
              </td>
            </tr>
          </tbody>
        </table>
      )}
      <p className="muted small">
        Read with care: small groups give wide intervals; texts that share wording can make their
        scores equal (a standard deviation of 0 is a warning sign); and a difference shows
        correlation with your grouping, not what the neuron "means".
      </p>
    </div>
  );
}

const idOf = (r: ExperimentRecord) => `${r.experiment}/${r.runId}`;

export function NeuronExplorer({
  info,
  onLoadCheckpoint,
  onAblate,
}: {
  info: ModelInfo | null;
  onLoadCheckpoint: (path: string) => void;
  /** Open the Experiment Lab's ablation form for this neuron. */
  onAblate: (layer: number, neuron: number) => void;
}) {
  const [sweeps, setSweeps] = useState<ExperimentRecord[] | null>(null);
  const [sweepId, setSweepId] = useState<string>('');
  const [data, setData] = useState<LoadedSweep | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [layer, setLayer] = useState(3);
  const [neuron, setNeuron] = useState(0);
  const [stat, setStat] = useState<StatName>('max');
  const [jump, setJump] = useState('');

  useEffect(() => {
    api.sweeps().then(
      (list) => {
        setSweeps(list);
        // Default: the latest neuron sweep (or whatever exists).
        const neurons = list.filter((r) => r.experiment === 'neuron-sweep');
        const latest = (neurons.length ? neurons : list).at(-1);
        if (latest) setSweepId((id) => id || idOf(latest));
      },
      (e: Error) => setError(e.message),
    );
  }, []);
  useEffect(() => {
    if (!sweepId) return;
    setData(null);
    api.loadSweep(sweepId).then(
      (d) => {
        setData(d);
        setLayer((l) =>
          d.sweep.meta.layers.includes(l) ? l : (d.sweep.meta.layers.at(-1) as number),
        );
        setNeuron((n) => (n < d.sweep.meta.dFF ? n : 0));
      },
      (e: Error) => setError(e.message),
    );
  }, [sweepId]);

  const gridValues = useMemo(
    () => data?.sweep.statForLayer(layer, stat) ?? null,
    [data, layer, stat],
  );
  const sweepCheckpoint = data?.manifest.checkpoint.path.replace(/^checkpoints\//, '');
  /** The latest neuron sweep, to show a neuron a feature writes to. */
  const neuronSweep = sweeps?.filter((r) => r.experiment === 'neuron-sweep').at(-1);
  const openNeuron = (l: number, n: number) => {
    if (!neuronSweep) return;
    setSweepId(idOf(neuronSweep));
    setLayer(l);
    setNeuron(n);
  };

  return (
    <section>
      <h1>Neuron Explorer</h1>
      {error && <p className="error">{error}</p>}
      {sweeps && sweeps.length === 0 && (
        <p className="muted">
          No neuron sweep found. Run{' '}
          <code>pnpm neuron-sweep --ckpt checkpoints/&lt;run&gt;/step-NNNNNN</code> first.
        </p>
      )}
      {sweeps && sweeps.length > 0 && (
        <div className="row controls-row">
          <label>
            sweep{' '}
            <select value={sweepId} onChange={(e) => setSweepId(e.target.value)}>
              {sweeps.map((s) => (
                <option key={idOf(s)} value={idOf(s)}>
                  {s.experiment === 'sae' ? 'SAE features' : 'neurons'} · {s.runId}
                </option>
              ))}
            </select>
          </label>
          {data && (
            <span className="muted">
              {data.manifest.checkpoint.path} · {data.sweep.meta.tokens.toLocaleString('en')}{' '}
              {data.split} tokens
              {data.kind === 'features' &&
                ` · ${data.sweep.meta.dFF.toLocaleString('en')} features of ${String(data.sweep.meta.source?.site ?? '')}`}
            </span>
          )}
        </div>
      )}
      {data && !data.dataMatches && (
        <p className="error">
          The dataset on disk differs from the one swept: the example contexts below may be wrong.
        </p>
      )}
      {data && info && sweepCheckpoint && info.path !== sweepCheckpoint && (
        <p className="note">
          The live probe and concept test use the loaded checkpoint ({info.path}), not the swept one
          ({sweepCheckpoint}).{' '}
          <button type="button" className="link" onClick={() => onLoadCheckpoint(sweepCheckpoint)}>
            Load {sweepCheckpoint}
          </button>
        </p>
      )}
      {data && gridValues && (
        <>
          <div className="card">
            <div className="row controls-row">
              <div className="tabs" role="tablist" aria-label="Layer">
                {data.sweep.meta.layers.map((l) => (
                  <button
                    key={l}
                    type="button"
                    role="tab"
                    aria-selected={l === layer}
                    className={l === layer ? 'tab active' : 'tab'}
                    onClick={() => setLayer(l)}
                  >
                    layer {l}
                  </button>
                ))}
              </div>
              <label>
                colour by{' '}
                <select value={stat} onChange={(e) => setStat(e.target.value as StatName)}>
                  {STAT_LABELS.map(([k, label]) => (
                    <option key={k} value={k}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const f = /^\s*F?(\d+)\s*$/i.exec(jump);
                  const ref =
                    data.kind === 'features'
                      ? f
                        ? { layer, neuron: Number(f[1]) }
                        : null
                      : parseNeuron(jump);
                  if (
                    ref &&
                    data.sweep.meta.layers.includes(ref.layer) &&
                    ref.neuron < data.sweep.meta.dFF
                  ) {
                    setLayer(ref.layer);
                    setNeuron(ref.neuron);
                  }
                }}
              >
                <label>
                  jump to{' '}
                  <input
                    value={jump}
                    onChange={(e) => setJump(e.target.value)}
                    placeholder={data.kind === 'features' ? 'F123' : 'L3N264'}
                    size={9}
                  />
                </label>
              </form>
            </div>
            <NeuronGrid
              values={gridValues}
              selected={neuron}
              onSelect={setNeuron}
              label={STAT_LABELS.find(([k]) => k === stat)?.[1] ?? stat}
              unit={data.kind === 'features' ? 'feature' : 'neuron'}
            />
          </div>
          <NeuronPage
            data={data}
            layer={layer}
            neuron={neuron}
            onAblate={() => onAblate(layer, neuron)}
            onOpenNeuron={neuronSweep ? openNeuron : null}
          />
          {data.kind === 'features' ? (
            <p className="muted">
              The live probe and the concept test work on neurons; for a feature, read its top
              examples and token ranking above.
            </p>
          ) : info ? (
            <>
              <Probe layer={layer} neuron={neuron} max={data.sweep.stats(layer, neuron).max} />
              <ConceptTest layer={layer} neuron={neuron} />
            </>
          ) : (
            <p className="muted">
              Choose a checkpoint in the top bar for the live probe and concept test.
            </p>
          )}
        </>
      )}
    </section>
  );
}
