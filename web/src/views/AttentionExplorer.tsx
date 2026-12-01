/**
 * Attention Explorer (spec §9.2, §11): where each token reads information
 * from, per layer and head. The matrices come from `patternMatrix` and
 * `attentionFrom` (src/interp/attention.ts, tested against hook_pattern).
 */
import { useEffect, useMemo, useState } from 'react';
import { attentionFrom, type HeadSummary, patternMatrix } from '../../../src/interp/attention';
import { Heatmap, Thumb } from '../charts/Heatmap';
import { modelClient } from '../lab';
import type { ModelInfo, RecordResult } from '../worker/service';

const show = (token: string) => JSON.stringify(token).slice(1, -1);
const causal = (q: number, k: number) => k > q;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const PATTERN_SITES = [{ regex: 'attn\\.hook_pattern$' }];

const DEFAULT_TEXT =
  'ROMEO:\nBut soft, what light through yonder window breaks?\nIt is the east, and Juliet is the sun.';
/** Passages for head summaries (one per paragraph). */
const DEFAULT_BATCH = [
  'ROMEO:\nBut soft, what light through yonder window breaks?\nIt is the east, and Juliet is the sun.',
  'JULIET:\nO Romeo, Romeo! wherefore art thou Romeo?\nDeny thy father and refuse thy name.',
  'KING RICHARD III:\nNow is the winter of our discontent\nMade glorious summer by this sun of York.',
  'First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.',
  'DUKE VINCENTIO:\nBe absolute for death; either death or life\nShall thereby be the sweeter.',
  'LADY CAPULET:\nWhat say you? can you love the gentleman?\nThis night you shall behold him at our feast.',
].join('\n\n');

function Note() {
  return (
    <aside className="note" role="note">
      <strong>Reading attention with care.</strong> An attention weight shows where a head{' '}
      <em>reads</em> information from, not <em>why</em> the model produced its output: the value
      vectors read can be small, later layers can ignore the result, and other paths contribute too.
      Patterns here are hypotheses; testing them needs interventions such as ablation (the button
      below the pattern opens the head in the Experiment Lab).
    </aside>
  );
}

function Arcs({ tokens, query, weights }: { tokens: string[]; query: number; weights: number[] }) {
  const step = 56;
  const W = Math.max(tokens.length * step, 300);
  const base = 150;
  const x = (i: number) => i * step + step / 2;
  return (
    <div className="arcs">
      <svg width={W} height={base + 28} role="img" aria-label={`Attention from token ${query}`}>
        {weights.map((w, k) => {
          if (w < 0.01) return null;
          const x0 = x(query);
          const x1 = x(k);
          const h = k === query ? 22 : Math.min(base - 10, 18 + Math.abs(x0 - x1) * 0.45);
          const d =
            k === query
              ? `M ${x0 - 6} ${base} C ${x0 - 14} ${base - h}, ${x0 + 14} ${base - h}, ${x0 + 6} ${base}`
              : `M ${x0} ${base} C ${x0} ${base - h}, ${x1} ${base - h}, ${x1} ${base}`;
          return (
            // biome-ignore lint/suspicious/noArrayIndexKey: one arc per key position
            <path key={k} className="arc" d={d} strokeWidth={1 + 9 * w} opacity={0.25 + 0.75 * w}>
              <title>
                {show(tokens[k] ?? '')} (pos {k}): {(100 * w).toFixed(1)}%
              </title>
            </path>
          );
        })}
        {tokens.map((t, i) => (
          <text
            // biome-ignore lint/suspicious/noArrayIndexKey: tokens are positions
            key={i}
            x={x(i)}
            y={base + 18}
            textAnchor="middle"
            className={
              i === query ? 'arc-token active' : i > query ? 'arc-token future' : 'arc-token'
            }
          >
            {show(t).slice(0, 7)}
          </text>
        ))}
      </svg>
    </div>
  );
}

function Summaries({ info }: { info: ModelInfo }) {
  const [batch, setBatch] = useState(DEFAULT_BATCH);
  const [rows, setRows] = useState<HeadSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const run = () => {
    setError(null);
    const texts = batch
      .split(/\n\s*\n/)
      .map((t) => t.trim())
      .filter(Boolean);
    modelClient.call('headSummaries', [texts]).then(setRows, (e: Error) => setError(e.message));
  };
  const max = (key: 'previous' | 'first' | 'self') => Math.max(...(rows ?? []).map((r) => r[key]));
  const cell = (r: HeadSummary, key: 'previous' | 'first' | 'self' | 'entropy') => (
    <td className="num">
      <span className="share">
        <span className="share-bar" style={{ width: `${100 * r[key]}%` }} />
      </span>{' '}
      <span className={key !== 'entropy' && r[key] === max(key) ? 'strong' : undefined}>
        {r[key].toFixed(2)}
      </span>
    </td>
  );
  return (
    <div className="card">
      <h2>Head summaries</h2>
      <p className="muted">
        Averages over every token (except the first) of these passages, one per paragraph, for{' '}
        {info.config.nLayer * info.config.nHead} heads. A head with "previous ≈ 1" reads the token
        before; "first ≈ 1" marks an attention sink; low entropy means focused attention.
      </p>
      <textarea
        value={batch}
        onChange={(e) => setBatch(e.target.value)}
        rows={5}
        aria-label="Passages"
        className="prompt"
      />
      <div className="row">
        <button type="button" onClick={run}>
          Summarize heads
        </button>
      </div>
      {error && <p className="error">{error}</p>}
      {rows && (
        <table>
          <thead>
            <tr>
              <th>head</th>
              <th className="num">previous token</th>
              <th className="num">first token</th>
              <th className="num">itself</th>
              <th className="num">entropy (0–1)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.layer}.${r.head}`}>
                <td>
                  L{r.layer} H{r.head}
                </td>
                {cell(r, 'previous')}
                {cell(r, 'first')}
                {cell(r, 'self')}
                {cell(r, 'entropy')}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

export function AttentionExplorer({
  info,
  onAblateHead,
}: {
  info: ModelInfo | null;
  /** Open the Experiment Lab's ablation form for a head, with this text as the prompt. */
  onAblateHead: (layer: number, head: number, prompt: string) => void;
}) {
  const [text, setText] = useState(DEFAULT_TEXT);
  const [submitted, setSubmitted] = useState(DEFAULT_TEXT);
  const [result, setResult] = useState<RecordResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [focus, setFocus] = useState<number | null>(null);

  useEffect(() => {
    if (!info?.path) return; // recorded again for every checkpoint
    let current = true;
    setError(null);
    modelClient
      .call('record', [[submitted], { sites: PATTERN_SITES }])
      .then((r) => {
        if (!current) return;
        setResult(r);
        setFocus((f) => (f !== null && f < (r.inputs[0]?.tokenIds.length ?? 0) ? f : null));
      })
      .catch((e: Error) => {
        if (!current) return;
        const tooLong = /has (\d+) tokens, more than the context of (\d+)/.exec(e.message);
        setError(
          tooLong
            ? `This text is ${tooLong[1]} tokens long; the model reads at most ${tooLong[2]}. Shorten it to see its attention.`
            : e.message,
        );
      });
    return () => {
      current = false;
    };
  }, [submitted, info?.path]);

  const tokens = result?.inputs[0]?.tokenStrings ?? [];
  const records = result?.records ?? [];
  const matrix = useMemo(() => {
    const r = records.find((x) => x.layer === layer);
    return r ? patternMatrix(r, head) : null;
  }, [records, layer, head]);
  const focusRows = useMemo(
    () => (focus === null ? null : attentionFrom(records, focus)),
    [records, focus],
  );

  if (!info) {
    return (
      <section>
        <h1>Attention Explorer</h1>
        <p className="muted">Choose a checkpoint in the top bar first.</p>
      </section>
    );
  }
  const { nLayer, nHead, nCtx } = info.config;
  const count = tokens.length;
  const thumbSize = 112;

  return (
    <section>
      <h1>Attention Explorer</h1>
      <Note />
      <div className="card">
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
            aria-label="Text"
          />
          <button type="submit">Show attention</button>
        </form>
        {error && <p className="error">{error}</p>}
        <p className="muted">
          {count} of at most {nCtx} tokens, as the tokenizer splits the text. Choose a token to see
          where it reads from.
        </p>
        <div className="token-chips">
          {tokens.map((t, i) => (
            <button
              // biome-ignore lint/suspicious/noArrayIndexKey: tokens are positions
              key={i}
              type="button"
              className={i === focus ? 'token-chip active' : 'token-chip'}
              title={`position ${i}, token id ${result?.inputs[0]?.tokenIds[i]}`}
              aria-pressed={i === focus}
              onClick={() => setFocus(i === focus ? null : i)}
            >
              {show(t)}
            </button>
          ))}
        </div>
      </div>

      <div className="columns attention">
        <div className="card">
          <div className="selectors">
            <div className="tabs" role="tablist" aria-label="Layer">
              {range(nLayer).map((l) => (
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
            <div className="tabs" role="tablist" aria-label="Head">
              {range(nHead).map((h) => (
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
          </div>
          {matrix && (
            <Heatmap
              values={matrix.values}
              rows={matrix.T}
              cols={matrix.T}
              rowLabels={tokens.map(show)}
              colLabels={tokens.map(show)}
              colLabel={(k) => `reads "${show(tokens[k] ?? '')}" (pos ${k})`}
              scale="sequential"
              range={[0, 1]}
              mask={causal}
              rowHeight={Math.max(5, Math.min(18, Math.floor(560 / matrix.T)))}
              cellWidth={Math.max(4, Math.min(18, Math.floor(560 / matrix.T)))}
              onCellClick={(q) => setFocus(q)}
              ariaLabel={`Attention pattern of layer ${layer} head ${head}: rows are tokens reading, columns tokens read from`}
            />
          )}
          <p className="muted small">
            Rows: the token that reads · columns: the token it reads from · empty upper triangle:
            later tokens, which a causal model can't see.
          </p>
          <button type="button" onClick={() => onAblateHead(layer, head, submitted)}>
            Ablate layer {layer} head {head} in the Experiment Lab
          </button>
        </div>
        <div className="card">
          <h2>All heads</h2>
          <div
            className="head-grid"
            style={{ gridTemplateColumns: `auto repeat(${nHead}, minmax(0, 1fr))` }}
          >
            <span />
            {range(nHead).map((h) => (
              <span key={h} className="muted small">
                head {h}
              </span>
            ))}
            {records.map((r) => (
              <div key={r.site} className="head-row">
                <span className="muted small">layer {r.layer}</span>
                {(r.heads as number[]).map((h) => {
                  const m = patternMatrix(r, h);
                  const selected = r.layer === layer && h === head;
                  return (
                    <button
                      key={h}
                      type="button"
                      className={selected ? 'thumb-button active' : 'thumb-button'}
                      aria-label={`layer ${r.layer} head ${h}`}
                      aria-pressed={selected}
                      onClick={() => {
                        setLayer(r.layer as number);
                        setHead(h);
                      }}
                    >
                      <Thumb
                        values={m.values}
                        rows={m.T}
                        cols={m.T}
                        size={thumbSize}
                        mask={causal}
                      />
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        </div>
      </div>

      {focus !== null && focusRows && (
        <div className="card">
          <h2>
            Where "{show(tokens[focus] ?? '')}" (position {focus}) reads from
          </h2>
          <p className="muted">
            Layer {layer}, head {head}: arc width and opacity show the attention weight (hover an
            arc for the value).
          </p>
          <Arcs
            tokens={tokens}
            query={focus}
            weights={focusRows.find((r) => r.layer === layer && r.head === head)?.weights ?? []}
          />
          <h2 className="spaced">Across all heads</h2>
          <Heatmap
            values={Float32Array.from(focusRows.flatMap((r) => r.weights))}
            rows={focusRows.length}
            cols={focus + 1}
            rowLabels={focusRows.map((r) => `layer ${r.layer} head ${r.head}`)}
            colLabels={tokens.slice(0, focus + 1).map(show)}
            colLabel={(k) => `reads "${show(tokens[k] ?? '')}" (pos ${k})`}
            rowsArePositions={false}
            scale="sequential"
            range={[0, 1]}
            rowHeight={16}
            onCellClick={(row) => {
              const r = focusRows[row];
              if (r) {
                setLayer(r.layer);
                setHead(r.head);
              }
            }}
            ariaLabel={`Attention from token ${focus} in every layer and head`}
          />
        </div>
      )}
      <Summaries info={info} />
    </section>
  );
}
