/**
 * Model Explorer (spec §11): layer overview with every hook site, activation
 * inspection for a prompt, parameter counts with weight histograms, and the
 * token embeddings in 2-D.
 */
import { useEffect, useMemo, useState } from 'react';
import { architecture, stageSites } from '../architecture';
import { Heatmap } from '../charts/Heatmap';
import { Histogram } from '../charts/Histogram';
import { Scatter } from '../charts/Scatter';
import { modelClient } from '../lab';
import type { EmbeddingProjection, ModelInfo, RecordResult, WeightStats } from '../worker/service';

const fmt = (n: number) => n.toLocaleString('en');
const show = (token: string) => JSON.stringify(token).slice(1, -1);
/** Keys after the query don't exist for causal attention: drawn empty. */
const causalMask = (q: number, k: number) => k > q;

/** Parameters per part of the model: embeddings, each block, the final LayerNorm. */
function groups(info: ModelInfo) {
  const sums = new Map<string, number>();
  for (const p of info.paramTable) {
    const parts = p.name.split('.');
    const group = parts[0] === 'blocks' ? `blocks.${parts[1]}` : (parts[0] as string);
    sums.set(group, (sums.get(group) ?? 0) + p.numel);
  }
  return [...sums.entries()];
}

function Architecture({
  info,
  selected,
  onSelect,
}: {
  info: ModelInfo;
  selected: string;
  onSelect: (site: string) => void;
}) {
  const stages = useMemo(() => architecture(info.config), [info.config]);
  return (
    <nav className="arch" aria-label="Model layers and hook sites">
      {stages.map((stage) => (
        <div key={stage.title} className="arch-stage">
          <div className="arch-title">{stage.title}</div>
          {stage.parts.map((part) => (
            <div key={part.sites[0]?.site} className={part.title ? 'arch-part boxed' : 'arch-part'}>
              {part.title && <div className="arch-part-title">{part.title}</div>}
              <div className="chips">
                {part.sites.map((s) => (
                  <button
                    key={s.site}
                    type="button"
                    className={s.site === selected ? 'chip active' : 'chip'}
                    title={`${s.site}: ${s.description}`}
                    aria-pressed={s.site === selected}
                    onClick={() => onSelect(s.site)}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      ))}
    </nav>
  );
}

function Activations({ info, site }: { info: ModelInfo; site: string }) {
  const [prompt, setPrompt] = useState(
    'ROMEO:\nBut soft, what light through yonder window breaks?',
  );
  const [submitted, setSubmitted] = useState(prompt);
  const [result, setResult] = useState<RecordResult | null>(null);
  const [head, setHead] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const node = useMemo(
    () => stageSites(architecture(info.config)).find((s) => s.site === site),
    [info.config, site],
  );

  useEffect(() => {
    let current = true;
    setError(null);
    // Re-record when the checkpoint changes too (the worker now holds other weights).
    if (!info.path) return;
    modelClient
      .call('record', [[submitted], { sites: [site] }])
      .then((r) => current && setResult(r))
      .catch((e: Error) => current && setError(e.message));
    return () => {
      current = false;
    };
  }, [submitted, site, info.path]);

  const record = result?.records[0];
  const tokens = result?.inputs[0]?.tokenStrings ?? [];
  let view: { values: Float32Array | Float64Array; rows: number; cols: number } | null = null;
  if (record) {
    if (record.axes[0] === 'head') {
      const [, T, C] = record.shape as [number, number, number];
      view = { values: record.data.subarray(head * T * C, (head + 1) * T * C), rows: T, cols: C };
    } else {
      const [T, C] = record.shape as [number, number];
      view = { values: record.data, rows: T, cols: C };
    }
  }
  const isPattern = record?.axes[2] === 'key';
  const colName = record ? (record.axes.at(-1) as string) : '';

  return (
    <div className="card">
      <h2>
        <code>{site}</code>
      </h2>
      <p className="muted">{node?.description}</p>
      <form
        className="row"
        onSubmit={(e) => {
          e.preventDefault();
          setSubmitted(prompt);
        }}
      >
        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={2}
          aria-label="Prompt"
        />
        <button type="submit">Record</button>
      </form>
      {error && <p className="error">{error}</p>}
      {record?.heads && (
        <div className="tabs" role="tablist" aria-label="Head">
          {record.heads.map((h) => (
            <button
              key={h}
              type="button"
              role="tab"
              aria-selected={h === head}
              className={h === head ? 'tab active' : 'tab'}
              onClick={() => setHead(h)}
            >
              head {h}
            </button>
          ))}
        </div>
      )}
      {record && view && (
        <Heatmap
          values={view.values}
          rows={view.rows}
          cols={view.cols}
          rowLabels={tokens.map(show)}
          colLabel={(c) =>
            isPattern ? `attends to "${show(tokens[c] ?? '')}" (pos ${c})` : `${colName} ${c}`
          }
          scale={isPattern ? 'sequential' : 'diverging'}
          {...(isPattern ? { range: [0, 1] as [number, number], mask: causalMask } : {})}
          ariaLabel={`${site} activations for the prompt`}
        />
      )}
    </div>
  );
}

function Parameters({ info }: { info: ModelInfo }) {
  const [selected, setSelected] = useState<string | null>(null);
  const [stats, setStats] = useState<WeightStats | null>(null);
  useEffect(() => {
    if (!selected) return;
    modelClient.call('weightStats', [selected, 40]).then(setStats, () => setStats(null));
  }, [selected]);
  const largest = Math.max(...info.paramTable.map((p) => p.numel));
  return (
    <div className="columns">
      <div className="card">
        <h2>Parameters</h2>
        <p className="muted">Choose a tensor to see the distribution of its weights.</p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>tensor</th>
                <th>shape</th>
                <th className="num">values</th>
                <th>share of {fmt(info.params)}</th>
              </tr>
            </thead>
            <tbody>
              {info.paramTable.map((p) => (
                <tr key={p.name} className={p.name === selected ? 'active' : undefined}>
                  <td>
                    <button type="button" className="link" onClick={() => setSelected(p.name)}>
                      <code>{p.name}</code>
                    </button>
                  </td>
                  <td>[{p.shape.join(', ')}]</td>
                  <td className="num">{fmt(p.numel)}</td>
                  <td>
                    <span className="share">
                      <span
                        className="share-bar"
                        style={{ width: `${(100 * p.numel) / largest}%` }}
                      />
                    </span>{' '}
                    {((100 * p.numel) / info.params).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <div className="card">
        <h2>{stats ? <code>{stats.name}</code> : 'Weight distribution'}</h2>
        {stats ? (
          <>
            <p className="muted">
              [{stats.shape.join(', ')}] · mean {stats.mean.toFixed(4)} · std {stats.std.toFixed(4)}{' '}
              · min {stats.min.toFixed(3)} · max {stats.max.toFixed(3)}
            </p>
            <Histogram
              counts={stats.counts}
              min={stats.min}
              max={stats.max}
              label={`Histogram of ${stats.name}`}
            />
          </>
        ) : (
          <p className="muted">Choose a tensor in the table.</p>
        )}
        <h2 className="spaced">By part</h2>
        <table>
          <tbody>
            {groups(info).map(([name, n]) => (
              <tr key={name}>
                <td>
                  <code>{name}</code>
                </td>
                <td className="num">{fmt(n)}</td>
                <td className="num">{((100 * n) / info.params).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function Embeddings({ info }: { info: ModelInfo }) {
  const [projection, setProjection] = useState<EmbeddingProjection | null>(null);
  const [query, setQuery] = useState('');
  useEffect(() => {
    setProjection(null);
    if (!info.path) return; // recomputed for every checkpoint
    modelClient.call('embeddingPca', []).then(setProjection, () => {});
  }, [info.path]);
  const matches = useMemo(() => {
    const set = new Set<number>();
    if (!projection || !query) return set;
    projection.tokens.forEach((t, i) => {
      if (t.includes(query)) set.add(i);
    });
    return set;
  }, [projection, query]);
  return (
    <div className="card">
      <h2>Token embeddings</h2>
      <p className="muted">
        All {fmt(info.config.vocabSize)} rows of <code>wte</code> projected onto their first two
        principal components
        {projection &&
          ` (${(100 * projection.explained[0]).toFixed(1)}% and ${(100 * projection.explained[1]).toFixed(1)}% of the variance)`}
        . Tokens the model uses in similar ways tend to lie close together.
      </p>
      <label>
        Highlight tokens containing{' '}
        <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="e.g. ing" />
      </label>{' '}
      {query && <span className="muted">{matches.size} matches</span>}
      {projection ? (
        <Scatter
          x={projection.x}
          y={projection.y}
          labels={projection.tokens}
          highlight={matches}
          ariaLabel="Token embeddings in two dimensions"
        />
      ) : (
        <p className="muted">computing…</p>
      )}
    </div>
  );
}

export function ModelExplorer({ info }: { info: ModelInfo | null }) {
  const [site, setSite] = useState('blocks.0.attn.hook_pattern');
  if (!info) {
    return (
      <section>
        <h1>Model Explorer</h1>
        <p className="muted">
          Choose a checkpoint above. It loads into a Web Worker, so the page stays responsive.
        </p>
      </section>
    );
  }
  const { config } = info;
  return (
    <section>
      <h1>Model Explorer</h1>
      <p className="muted">
        {info.path} · {info.dtype} · loaded in {Math.round(info.loadMs)} ms
      </p>
      <div className="stats">
        <div className="stat">
          <div className="stat-label">Parameters</div>
          <div className="stat-value">{fmt(info.params)}</div>
        </div>
        <div className="stat">
          <div className="stat-label">Training step</div>
          <div className="stat-value">{info.step === null ? '–' : fmt(info.step)}</div>
        </div>
        <div className="stat">
          <div className="stat-label">
            Validation loss{info.valStep !== null ? ` (step ${fmt(info.valStep)})` : ''}
          </div>
          <div className="stat-value">{info.valLoss === null ? '–' : info.valLoss.toFixed(3)}</div>
        </div>
        <div className="stat">
          <div className="stat-label">Layers × heads · d_model · d_ff</div>
          <div className="stat-value">
            {config.nLayer}×{config.nHead} · {config.dModel} · {config.dFF}
          </div>
        </div>
      </div>
      <div className="explorer">
        <Architecture info={info} selected={site} onSelect={setSite} />
        <Activations info={info} site={site} />
      </div>
      <Parameters info={info} />
      <Embeddings info={info} />
    </section>
  );
}
