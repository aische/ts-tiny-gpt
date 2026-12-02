/**
 * Text Generation (spec §11): prompt, sampling controls, streamed output with
 * every token shaded by how unlikely the model found it, and its top-10
 * alternatives on hover or focus. Up to three checkpoints run side by side
 * with the same prompt and seed, each in its own worker, so differences come
 * from the weights. Same settings as `pnpm generate` give the same text.
 */
import { useEffect, useRef, useState } from 'react';
import type { RunCheckpoints } from '../api';
import { createModelClient, modelClient } from '../lab';
import type { ModelClient } from '../worker/client';
import type { ModelInfo, TokenEvent } from '../worker/service';

interface Settings {
  temperature: number;
  topK: number;
  topP: number;
  maxNewTokens: number;
  seed: number;
  stopAtEot: boolean;
}

/** Defaults match the CLI (scripts/generate.ts). */
const DEFAULTS: Settings = {
  temperature: 0.8,
  topK: 40,
  topP: 1,
  maxNewTokens: 200,
  seed: 1,
  stopAtEot: true,
};

interface Column {
  path: string;
  status: 'empty' | 'loading' | 'ready' | 'running' | 'done' | 'stopped' | 'error';
  tokens: TokenEvent[];
  message?: string;
  ms?: number;
}

/** Background band by probability: unlikely tokens stand out. */
const band = (p: number) => (p >= 0.5 ? 0 : p >= 0.1 ? 1 : p >= 0.02 ? 2 : 3);
const show = (t: string) => JSON.stringify(t).slice(1, -1);

type Hover = { token: TokenEvent; rect: DOMRect; key: string };

function Output({
  prompt,
  column,
  columnIndex,
  colour,
  pinned,
  onHover,
  onPin,
}: {
  prompt: string;
  column: Column;
  columnIndex: number;
  colour: boolean;
  pinned: string | null;
  onHover: (h: Hover | null) => void;
  onPin: (h: Hover) => void;
}) {
  return (
    <div className="output" aria-live="polite">
      <span className="prompt-text">{prompt}</span>
      {column.tokens.map((t, i) => {
        const key = `${columnIndex}:${i}`;
        const at = (el: HTMLElement): Hover => ({
          token: t,
          rect: el.getBoundingClientRect(),
          key,
        });
        return (
          // biome-ignore lint/a11y/useSemanticElements: a <button> is an inline block, so a token containing a line break would break inside its own box instead of in the text flow
          <span
            key={key}
            role="button"
            tabIndex={0}
            aria-label={`${show(t.token)}, probability ${(100 * t.prob).toFixed(1)}%`}
            aria-pressed={pinned === key}
            className={`tok${colour ? ` band-${band(t.prob)}` : ''}${pinned === key ? ' pinned' : ''}`}
            onMouseEnter={(e) => onHover(at(e.currentTarget))}
            onFocus={(e) => onHover(at(e.currentTarget))}
            onMouseLeave={() => onHover(null)}
            onBlur={() => onHover(null)}
            onClick={(e) => onPin(at(e.currentTarget))}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onPin(at(e.currentTarget));
              }
            }}
          >
            {t.delta}
          </span>
        );
      })}
    </div>
  );
}

/** Checkpoints to put side by side (from Run Comparison, 904); the first is loaded as the main model by App. */
export interface GenerationLink {
  paths: string[];
  nonce: number;
}

export function TextGeneration({
  info,
  runs,
  link = null,
}: {
  info: ModelInfo | null;
  runs: RunCheckpoints[] | null;
  link?: GenerationLink | null;
}) {
  const [prompt, setPrompt] = useState('ROMEO:\n');
  const [settings, setSettings] = useState<Settings>(DEFAULTS);
  const [colour, setColour] = useState(true);
  const [extra, setExtra] = useState<Column[]>([]);
  const [main, setMain] = useState<Column>({ path: '', status: 'empty', tokens: [] });
  const [hover, setHover] = useState<Hover | null>(null);
  const [pinned, setPinned] = useState<Hover | null>(null);
  const shown = hover ?? pinned;
  const extraClients = useRef<ModelClient[]>([]);
  const [ran, setRan] = useState(prompt);

  useEffect(() => {
    setMain({ path: info?.path ?? '', status: info ? 'ready' : 'empty', tokens: [] });
  }, [info]);
  useEffect(
    () => () => {
      for (const c of extraClients.current) c.terminate();
    },
    [],
  );

  const set = <K extends keyof Settings>(key: K, value: Settings[K]) =>
    setSettings((s) => ({ ...s, [key]: value }));
  const clientOf = (i: number) =>
    i === 0 ? modelClient : (extraClients.current[i - 1] as ModelClient);
  const update = (i: number, change: (c: Column) => Column) =>
    i === 0
      ? setMain(change)
      : setExtra((cols) => cols.map((c, j) => (j === i - 1 ? change(c) : c)));

  const choose = (slot: number, path: string) => {
    if (!extraClients.current[slot]) extraClients.current[slot] = createModelClient();
    setExtra((cols) => {
      const next = [...cols];
      next[slot] = { path, status: path ? 'loading' : 'empty', tokens: [] };
      return next;
    });
    if (!path) return;
    (extraClients.current[slot] as ModelClient)
      .call('load', [path])
      .then(() => update(slot + 1, (c) => ({ ...c, status: 'ready' })))
      .catch((e: Error) =>
        update(slot + 1, (c) => ({ ...c, status: 'error', message: e.message })),
      );
  };

  // biome-ignore lint/correctness/useExhaustiveDependencies: runs once per link (nonce); choose() only sets state and loads workers
  useEffect(() => {
    if (!link) return;
    for (const slot of [0, 1]) {
      const path = link.paths[slot + 1] ?? '';
      if (path || extra[slot]?.path) choose(slot, path); // no worker for a slot that stays empty
    }
  }, [link?.nonce]);

  const columns = [main, ...extra];
  const running = columns.some((c) => c.status === 'running');

  const generate = () => {
    setRan(prompt);
    const options = {
      maxNewTokens: settings.maxNewTokens,
      temperature: settings.temperature,
      ...(settings.topK > 0 ? { topK: settings.topK } : {}),
      topP: settings.topP,
      seed: settings.seed,
      stopAtEot: settings.stopAtEot,
      alternatives: 10,
    };
    columns.forEach((column, i) => {
      if (!['ready', 'done', 'stopped'].includes(column.status)) return;
      const tokens: TokenEvent[] = [];
      const t0 = performance.now();
      update(i, (c) => ({ ...c, status: 'running', tokens: [], message: '' }));
      clientOf(i)
        .call('generate', [prompt, options], (t) => {
          tokens.push(t);
          update(i, (c) => ({ ...c, tokens: [...tokens] }));
        })
        .then((r) =>
          update(i, (c) => ({
            ...c,
            status: 'done',
            ms: performance.now() - t0,
            message: r.stopReason === 'eot' ? 'stopped at <|endoftext|>' : '',
          })),
        )
        .catch((e: Error) =>
          update(i, (c) =>
            e.name === 'CancelledError'
              ? { ...c, status: 'stopped' }
              : { ...c, status: 'error', message: e.message },
          ),
        );
    });
  };

  const stop = () => {
    columns.forEach((column, i) => {
      if (column.status === 'running') void clientOf(i).cancel();
    });
  };

  const label = (path: string) => {
    for (const r of runs ?? []) {
      const c = r.checkpoints.find((x) => x.path === path);
      if (c) return `${path}${c.valLoss !== null ? ` · val ${c.valLoss.toFixed(2)}` : ''}`;
    }
    return path;
  };

  return (
    <section>
      <h1>Text Generation</h1>
      {!info && <p className="muted">Choose a checkpoint in the top bar first.</p>}
      <div className="card">
        <textarea
          className="prompt"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={3}
          aria-label="Prompt"
        />
        <div className="controls">
          <label>
            temperature {settings.temperature.toFixed(2)}
            <input
              type="range"
              min={0}
              max={2}
              step={0.05}
              value={settings.temperature}
              onChange={(e) => set('temperature', Number(e.target.value))}
            />
          </label>
          <label>
            top-k (0 = off)
            <input
              type="number"
              min={0}
              value={settings.topK}
              onChange={(e) => set('topK', Number(e.target.value))}
            />
          </label>
          <label>
            top-p
            <input
              type="number"
              min={0.01}
              max={1}
              step={0.05}
              value={settings.topP}
              onChange={(e) => set('topP', Number(e.target.value))}
            />
          </label>
          <label>
            max tokens
            <input
              type="number"
              min={1}
              max={1000}
              value={settings.maxNewTokens}
              onChange={(e) => set('maxNewTokens', Number(e.target.value))}
            />
          </label>
          <label>
            seed
            <input
              type="number"
              value={settings.seed}
              onChange={(e) => set('seed', Number(e.target.value))}
            />
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={settings.stopAtEot}
              onChange={(e) => set('stopAtEot', e.target.checked)}
            />{' '}
            stop at end of text
          </label>
        </div>
        <div className="row">
          <button type="button" onClick={generate} disabled={!info || running}>
            Generate
          </button>
          <button type="button" className="secondary" onClick={stop} disabled={!running}>
            Stop
          </button>
          <label className="check">
            <input type="checkbox" checked={colour} onChange={(e) => setColour(e.target.checked)} />{' '}
            shade by probability
          </label>
          {colour && (
            <span className="bands" aria-hidden="true">
              <span className="tok band-0">≥ 0.5</span>
              <span className="tok band-1">≥ 0.1</span>
              <span className="tok band-2">≥ 0.02</span>
              <span className="tok band-3">&lt; 0.02</span>
            </span>
          )}
        </div>
        <div className="row compare">
          {[0, 1].map((slot) => (
            <label key={slot}>
              compare with{' '}
              <select
                value={extra[slot]?.path ?? ''}
                onChange={(e) => choose(slot, e.target.value)}
              >
                <option value="">—</option>
                {runs?.map((r) => (
                  <optgroup key={r.run} label={r.run}>
                    {r.checkpoints.map((c) => (
                      <option key={c.path} value={c.path}>
                        {c.name}
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
            </label>
          ))}
        </div>
      </div>
      <div className="gen-columns">
        {columns.map((column, i) =>
          column.status === 'empty' ? null : (
            // biome-ignore lint/suspicious/noArrayIndexKey: columns are fixed slots (main, compare 1, compare 2)
            <div key={i} className="card gen-column">
              <div className="gen-head">
                <strong>{label(column.path)}</strong>
                <span className="muted">
                  {column.status === 'loading' && 'loading…'}
                  {column.status === 'running' && `${column.tokens.length} tokens…`}
                  {column.status === 'done' &&
                    `${column.tokens.length} tokens in ${((column.ms ?? 0) / 1000).toFixed(1)} s ${column.message ?? ''}`}
                  {column.status === 'stopped' && `stopped after ${column.tokens.length} tokens`}
                  {column.status === 'error' && <span className="error">{column.message}</span>}
                </span>
              </div>
              {column.tokens.length > 0 && (
                <Output
                  prompt={ran}
                  column={column}
                  columnIndex={i}
                  colour={colour}
                  pinned={pinned?.key ?? null}
                  onHover={setHover}
                  onPin={(h) => setPinned((p) => (p?.key === h.key ? null : h))}
                />
              )}
            </div>
          ),
        )}
      </div>
      {shown && (
        <div
          className="tooltip"
          role="tooltip"
          style={{ left: shown.rect.left, top: shown.rect.bottom + 6 }}
        >
          <div>
            <code>{show(shown.token.token)}</code> · p = {shown.token.prob.toFixed(3)}
          </div>
          <table>
            <tbody>
              {shown.token.alternatives.map((a) => (
                <tr key={a.token} className={a.token === shown.token.token ? 'active' : undefined}>
                  <td>
                    <code>{show(a.token)}</code>
                  </td>
                  <td className="num">{(100 * a.prob).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
