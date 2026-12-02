/**
 * Experiment Lab (spec §11, issue 805): ablation, steering and similarity on
 * the loaded checkpoint, run in the model worker, plus a browser for the
 * experiment records with a comparison of two of them.
 *
 * The worker runs the functions of src/interp/lab.ts. "Save as record"
 * writes experiments/lab-<name>/<run-id>/ through the lab server, and
 * `pnpm exp rerun` of that record runs the same functions on the same
 * checkpoint in Node and checks that the results are identical.
 */
import { type ReactNode, useCallback, useEffect, useState } from 'react';
import { diffResults, type ExperimentManifest, toJson } from '../../../src/interp/experiment';
import {
  ABLATION_PROBE_DEFAULTS,
  type AblationProbeConfig,
  type AblationProbeResult,
  type LabExperiment,
  SIMILARITY_PROBE_DEFAULTS,
  type SimilarityProbeConfig,
  type SimilarityProbeResult,
  STEERING_PROBE_DEFAULTS,
  type SteeringProbeConfig,
  type SteeringProbeResult,
} from '../../../src/interp/lab';
import { api, type ExperimentRecord } from '../api';
import { modelClient } from '../lab';
import { CancelledError } from '../worker/client';
import type { ModelInfo } from '../worker/service';

const show = (s: string) => JSON.stringify(s).slice(1, -1);
const pct = (v: number) => `${(100 * v).toFixed(2)}%`;
const lines = (text: string) =>
  text
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);

/** A request from another view to ablate a neuron or head (deep link). */
export interface AblationLink {
  layer: number;
  component: 'neurons' | 'heads';
  index: number;
  prompt?: string;
  /** Changes with every request, so the same link can be followed twice. */
  nonce: number;
}

/** Links already followed (a remounted view must not apply one again over later edits). */
const followed = { form: 0, tab: 0 };

type Tab = 'ablation' | 'steering' | 'similarity' | 'records';
const TABS: [Tab, string][] = [
  ['ablation', 'Ablation'],
  ['steering', 'Steering'],
  ['similarity', 'Similarity'],
  ['records', 'Records'],
];

/** A configuration kept in localStorage, so forms survive switching sections and reloads. */
function useStoredConfig<C>(key: string, fallback: C): [C, (c: C) => void] {
  const [value, setValue] = useState<C>(() => {
    try {
      const stored = localStorage.getItem(key);
      if (!stored) return fallback;
      const parsed = JSON.parse(stored) as C;
      return typeof fallback === 'object' ? { ...fallback, ...parsed } : parsed;
    } catch {
      return fallback;
    }
  });
  const set = useCallback(
    (c: C) => {
      localStorage.setItem(key, JSON.stringify(c));
      setValue(c);
    },
    [key],
  );
  return [value, set];
}

// --- Running and saving (shared by the three experiments) ---

interface Run<C, R> {
  experiment: LabExperiment;
  checkpoint: string;
  /** The worker's matmul numerics, recorded so `pnpm exp rerun` uses the same (902). */
  backend: 'cpu' | 'wasm-simd';
  config: C;
  result: R;
  ms: number;
}

type RunState<C, R> =
  | { status: 'idle' }
  | { status: 'running'; started: number }
  | { status: 'error'; message: string }
  | { status: 'done'; run: Run<C, R> };

type SaveState =
  | { status: 'idle' }
  | { status: 'saving' }
  | { status: 'saved'; dir: string; rerun: string }
  | { status: 'error'; message: string };

async function saveRecord(run: Run<unknown, unknown>) {
  const response = await fetch('/api/experiments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: toJson({
      experiment: run.experiment,
      checkpoint: run.checkpoint,
      backend: run.backend,
      config: run.config,
      results: run.result,
    }),
  });
  const body = (await response.json()) as { dir?: string; rerun?: string; error?: string };
  if (!response.ok) throw new Error(body.error ?? `HTTP ${response.status}`);
  return body as { dir: string; rerun: string };
}

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(performance.now());
  useEffect(() => {
    const t = setInterval(() => setNow(performance.now()), 200);
    return () => clearInterval(t);
  }, []);
  return <>{((now - since) / 1000).toFixed(1)} s</>;
}

/**
 * Run button, status, cancel and save for one experiment; `children` is the
 * form, `render` shows a result.
 */
function Panel<C, R>({
  experiment,
  info,
  build,
  call,
  render,
  children,
}: {
  experiment: LabExperiment;
  info: ModelInfo;
  /** The configuration from the form, or what is wrong with it. */
  build: () => C | string;
  call: (config: C) => Promise<R>;
  render: (config: C, result: R) => ReactNode;
  children: ReactNode;
}) {
  const [state, setState] = useState<RunState<C, R>>({ status: 'idle' });
  const [save, setSave] = useState<SaveState>({ status: 'idle' });
  const built = build();
  const run = () => {
    if (typeof built === 'string') return;
    const started = performance.now();
    setState({ status: 'running', started });
    setSave({ status: 'idle' });
    const checkpoint = info.path;
    const backend = info.numerics ?? 'cpu';
    call(built).then(
      (result) =>
        setState({
          status: 'done',
          run: {
            experiment,
            checkpoint,
            backend,
            config: built,
            result,
            ms: performance.now() - started,
          },
        }),
      (e: Error) =>
        setState(
          e instanceof CancelledError
            ? { status: 'idle' }
            : { status: 'error', message: e.message },
        ),
    );
  };
  const done = state.status === 'done' ? state.run : null;
  const stale = done && JSON.stringify(done.config) !== JSON.stringify(built);
  return (
    <>
      <div className="card">
        {children}
        <div className="row lab-actions">
          <button
            type="button"
            onClick={run}
            disabled={typeof built === 'string' || state.status === 'running'}
          >
            Run
          </button>
          {state.status === 'running' && (
            <>
              <button type="button" className="secondary" onClick={() => modelClient.cancel()}>
                Cancel
              </button>
              <span className="muted" role="status">
                running… <Elapsed since={state.started} />
              </span>
            </>
          )}
          {typeof built === 'string' && <span className="error">{built}</span>}
          {state.status === 'error' && <span className="error">{state.message}</span>}
        </div>
      </div>
      {done && (
        <div className="card">
          <div className="row lab-actions">
            <span className="muted">
              {done.checkpoint} · {(done.ms / 1000).toFixed(1)} s in the browser ({done.backend})
            </span>
            <button
              type="button"
              onClick={() => {
                setSave({ status: 'saving' });
                saveRecord(done).then(
                  (r) => setSave({ status: 'saved', ...r }),
                  (e: Error) => setSave({ status: 'error', message: e.message }),
                );
              }}
              disabled={save.status === 'saving' || save.status === 'saved'}
            >
              Save as record
            </button>
            {save.status === 'saved' && (
              <span role="status">
                Saved to <code>{save.dir}</code>. Check it in Node: <code>{save.rerun}</code>
              </span>
            )}
            {save.status === 'error' && <span className="error">{save.message}</span>}
          </div>
          {stale && (
            <p className="muted small">
              The form has changed since this run; the result and a saved record are for the
              configuration it was run with.
            </p>
          )}
          {render(done.config, done.result)}
        </div>
      )}
    </>
  );
}

// --- Shared result pieces ---

/** Length of the common prefix of two strings. */
function common(a: string, b: string): number {
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  return i;
}

/** A generated text after its prompt; with `against`, the part after the first difference is marked. */
function Generated({ prompt, text, against }: { prompt: string; text: string; against?: string }) {
  const same = against === undefined ? text.length : common(text, against);
  return (
    <div className="output">
      <span className="prompt-text">{prompt}</span>
      {text.slice(0, same)}
      {same < text.length && <mark className="diverged">{text.slice(same)}</mark>}
    </div>
  );
}

function Stats({ items }: { items: [string, ReactNode][] }) {
  return (
    <div className="stats">
      {items.map(([k, v]) => (
        <div key={k} className="stat small-stat">
          <div className="stat-label">{k}</div>
          <div className="stat-value">{v}</div>
        </div>
      ))}
    </div>
  );
}

function Prob({ p }: { p: number }) {
  return (
    <>
      <span className="share">
        <span className="share-bar" style={{ width: `${100 * p}%` }} />
      </span>{' '}
      {pct(p)}
    </>
  );
}

// --- Ablation ---

function AblationResult({ config, r }: { config: AblationProbeConfig; r: AblationProbeResult }) {
  const c = r.comparison;
  const g = r.generation;
  return (
    <>
      <Stats
        items={[
          ['KL(base ‖ ablated)', `${c.kl.toFixed(4)} nats`],
          ['top token', c.argmaxChanged ? 'changed' : 'unchanged'],
          ['generation', g.identical ? 'identical' : `same for ${g.sameTokens} of ${g.total}`],
        ]}
      />
      <div className="columns">
        {c.targets.length > 0 && (
          <div>
            <h3>Targets</h3>
            <table>
              <thead>
                <tr>
                  <th>token</th>
                  <th className="num">intact</th>
                  <th className="num">ablated</th>
                  <th className="num">rank</th>
                </tr>
              </thead>
              <tbody>
                {c.targets.map((t) => (
                  <tr key={t.id}>
                    <td>
                      <code>{show(t.token)}</code>
                    </td>
                    <td className="num">{pct(t.base)}</td>
                    <td className="num">{pct(t.ablated)}</td>
                    <td className="num">
                      {t.rankBase} → {t.rankAblated}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <div>
          <h3>Biggest changes in the next token</h3>
          <table>
            <thead>
              <tr>
                <th>token</th>
                <th className="num">intact</th>
                <th className="num">ablated</th>
              </tr>
            </thead>
            <tbody>
              {c.biggestChanges.map((t) => (
                <tr key={t.id}>
                  <td>
                    <code>{show(t.token)}</code>
                  </td>
                  <td className="num">
                    <Prob p={t.base} />
                  </td>
                  <td className="num">
                    <Prob p={t.ablated} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <h3 className="spaced">Generation (seed {config.generation.seed})</h3>
      <div className="gen-columns">
        <div>
          <div className="muted small">intact</div>
          <Generated prompt={config.prompt} text={g.base} />
        </div>
        <div>
          <div className="muted small">ablated (marked from the first difference)</div>
          <Generated prompt={config.prompt} text={g.ablated} against={g.base} />
        </div>
      </div>
    </>
  );
}

type AblationForm = Omit<AblationProbeConfig, 'indices' | 'targets'> & {
  indices: string;
  targets: string;
};
const ablationForm = (c: AblationProbeConfig): AblationForm => ({
  ...c,
  indices: c.indices.join(', '),
  targets: c.targets.map((t) => JSON.stringify(t)).join(', '),
});

function GenerationFields<F extends { generation: AblationProbeConfig['generation'] }>({
  form,
  set,
}: {
  form: F;
  set: (f: F) => void;
}) {
  const g = form.generation;
  const field = (key: keyof typeof g, label: string, step = 1) => (
    <label>
      {label}
      <input
        type="number"
        step={step}
        value={g[key]}
        onChange={(e) => set({ ...form, generation: { ...g, [key]: Number(e.target.value) } })}
      />
    </label>
  );
  return (
    <>
      {field('maxNewTokens', 'new tokens')}
      {field('temperature', 'temperature', 0.1)}
      {field('topK', 'top-k')}
      {field('seed', 'seed')}
    </>
  );
}

function AblationPanel({ info, link }: { info: ModelInfo; link: AblationLink | null }) {
  const [form, setForm] = useStoredConfig('lab.ablation', ablationForm(ABLATION_PROBE_DEFAULTS));
  const { nLayer, nHead, dFF } = info.config;
  // biome-ignore lint/correctness/useExhaustiveDependencies: follow each new link once (by its nonce)
  useEffect(() => {
    if (!link || link.nonce === followed.form) return;
    followed.form = link.nonce;
    setForm({
      ...form,
      layer: link.layer,
      component: link.component,
      indices: String(link.index),
      ...(link.prompt !== undefined ? { prompt: link.prompt } : {}),
    });
  }, [link?.nonce]);

  const build = (): AblationProbeConfig | string => {
    const size = form.component === 'neurons' ? dFF : nHead;
    if (!(form.layer >= 0 && form.layer < nLayer)) return `layer must be 0–${nLayer - 1}`;
    const indices = form.indices
      .split(/[\s,]+/)
      .filter(Boolean)
      .map(Number);
    if (indices.length === 0) return `choose at least one ${form.component.slice(0, -1)}`;
    if (indices.some((i) => !(Number.isInteger(i) && i >= 0 && i < size)))
      return `${form.component} are numbered 0–${size - 1}`;
    let targets: string[];
    try {
      targets = form.targets.trim() ? (JSON.parse(`[${form.targets}]`) as string[]) : [];
      if (!targets.every((t) => typeof t === 'string')) throw new Error();
    } catch {
      return 'targets: quoted tokens separated by commas, e.g. ":", " love"';
    }
    if (form.prompt.length === 0) return 'the prompt is empty';
    return { ...form, indices: [...new Set(indices)], targets };
  };

  return (
    <Panel
      experiment="lab-ablation"
      info={info}
      build={build}
      call={(config) => modelClient.call('ablationProbe', [config])}
      render={(config, r) => <AblationResult config={config} r={r} />}
    >
      <p className="muted">
        Switch neurons (MLP, after GELU) or attention heads (their output before the projection)
        off, by setting them to zero or to their mean over validation text, and compare the
        prediction after the prompt and a generation with the same seed.
      </p>
      <textarea
        className="prompt"
        rows={3}
        value={form.prompt}
        onChange={(e) => setForm({ ...form, prompt: e.target.value })}
        aria-label="Prompt"
      />
      <div className="controls">
        <label>
          layer
          <input
            type="number"
            min={0}
            max={nLayer - 1}
            value={form.layer}
            onChange={(e) => setForm({ ...form, layer: Number(e.target.value) })}
          />
        </label>
        <label>
          what
          <select
            value={form.component}
            onChange={(e) =>
              setForm({ ...form, component: e.target.value as AblationForm['component'] })
            }
          >
            <option value="neurons">neurons (0–{dFF - 1})</option>
            <option value="heads">heads (0–{nHead - 1})</option>
          </select>
        </label>
        <label>
          numbers
          <input
            value={form.indices}
            onChange={(e) => setForm({ ...form, indices: e.target.value })}
            placeholder="264, 9"
            size={12}
          />
        </label>
        <label>
          set to
          <select
            value={form.mode}
            onChange={(e) => setForm({ ...form, mode: e.target.value as AblationForm['mode'] })}
          >
            <option value="mean">mean</option>
            <option value="zero">zero</option>
          </select>
        </label>
        <label>
          target tokens
          <input
            value={form.targets}
            onChange={(e) => setForm({ ...form, targets: e.target.value })}
            placeholder='":", " love"'
            size={14}
          />
        </label>
        <GenerationFields form={form} set={setForm} />
      </div>
    </Panel>
  );
}

// --- Steering ---

function SteeringResult({ config, r }: { config: SteeringProbeConfig; r: SteeringProbeResult }) {
  const conditions = [
    ['base', 'no steering'],
    ['steered', `steered (scale ${config.scale})`],
    ['control', 'random direction, same norm'],
  ] as const;
  return (
    <>
      <Stats
        items={[
          ['direction norm', r.norm.toFixed(2)],
          ['typical activation norm', r.activationNorm.toFixed(2)],
          ['push', `${(100 * r.relativePush).toFixed(0)}% of it`],
        ]}
      />
      <h3>Next token after the prompt</h3>
      <div className="gen-columns">
        {conditions.map(([k, label]) => (
          <table key={k}>
            <thead>
              <tr>
                <th colSpan={2}>{label}</th>
              </tr>
            </thead>
            <tbody>
              {r.next[k].map((t) => (
                <tr key={t.token}>
                  <td>
                    <code>{show(t.token)}</code>
                  </td>
                  <td className="num">
                    <Prob p={t.prob} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ))}
      </div>
      <h3 className="spaced">Generation (seed {config.generation.seed})</h3>
      <div className="gen-columns">
        {conditions.map(([k, label]) => (
          <div key={k}>
            <div className="muted small">{label}</div>
            <Generated
              prompt={config.prompt}
              text={r.generation[k]}
              {...(k === 'base' ? {} : { against: r.generation.base })}
            />
          </div>
        ))}
      </div>
    </>
  );
}

type SteeringForm = Omit<SteeringProbeConfig, 'groupA' | 'groupB'> & {
  groupA: string;
  groupB: string;
};
const steeringForm = (c: SteeringProbeConfig): SteeringForm => ({
  ...c,
  groupA: c.groupA.join('\n'),
  groupB: c.groupB.join('\n'),
});

function SteeringPanel({ info }: { info: ModelInfo }) {
  const [form, setForm] = useStoredConfig('lab.steering', steeringForm(STEERING_PROBE_DEFAULTS));
  const { nLayer } = info.config;
  const build = (): SteeringProbeConfig | string => {
    if (!(form.layer >= 0 && form.layer < nLayer)) return `layer must be 0–${nLayer - 1}`;
    const groupA = lines(form.groupA);
    const groupB = lines(form.groupB);
    if (groupA.length === 0 || groupB.length === 0) return 'both groups need at least one text';
    if (form.prompt.length === 0) return 'the prompt is empty';
    if (!Number.isFinite(form.scale)) return 'scale must be a number';
    return { ...form, groupA, groupB };
  };
  return (
    <Panel
      experiment="lab-steering"
      info={info}
      build={build}
      call={(config) => modelClient.call('steeringProbe', [config])}
      render={(config, r) => <SteeringResult config={config} r={r} />}
    >
      <p className="muted">
        The direction is the mean residual stream of group A minus that of group B after a block
        (each text averaged over its tokens). Generation adds scale × direction at every position; a
        negative scale steers towards B. A random direction of the same norm is the control.
      </p>
      <div className="columns">
        <label className="stacked">
          group A (one text per line)
          <textarea
            className="prompt"
            rows={5}
            value={form.groupA}
            onChange={(e) => setForm({ ...form, groupA: e.target.value })}
          />
        </label>
        <label className="stacked">
          group B
          <textarea
            className="prompt"
            rows={5}
            value={form.groupB}
            onChange={(e) => setForm({ ...form, groupB: e.target.value })}
          />
        </label>
      </div>
      <label className="stacked">
        <span>
          prompt{' '}
          {form.prompt.trim() === '' && form.prompt !== '' && (
            <span className="small">(only whitespace: “{show(form.prompt)}”)</span>
          )}
        </span>
        <textarea
          className="prompt"
          rows={2}
          value={form.prompt}
          onChange={(e) => setForm({ ...form, prompt: e.target.value })}
        />
      </label>
      <div className="controls">
        <label>
          after block
          <input
            type="number"
            min={0}
            max={nLayer - 1}
            value={form.layer}
            onChange={(e) => setForm({ ...form, layer: Number(e.target.value) })}
          />
        </label>
        <label>
          scale
          <input
            type="number"
            step={0.5}
            value={form.scale}
            onChange={(e) => setForm({ ...form, scale: Number(e.target.value) })}
          />
        </label>
        <GenerationFields form={form} set={setForm} />
      </div>
    </Panel>
  );
}

// --- Similarity ---

function SimilarityResult({ r }: { r: SimilarityProbeResult }) {
  const short = (site: string) =>
    site === 'hook_embed'
      ? 'embedding'
      : site.replace(/^blocks\.(\d+)\.hook_resid_post$/, 'after block $1');
  const split = Object.entries(r.words).filter(([, w]) => w.multiToken);
  return (
    <>
      <p className="muted">
        Cosine similarity of each pair's representations (averaged over the contexts), after
        subtracting the mean over all words compared; z: how far above random pairs of frequent
        words at the same site it lies.
      </p>
      <div className="scroll-x">
        <table>
          <thead>
            <tr>
              <th>pair</th>
              {r.sites.map((s) => (
                <th key={s} className="num">
                  {short(s)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {r.pairs.map((p) => (
              <tr key={`${p.a}/${p.b}`}>
                <td>
                  {p.a} / {p.b}
                </td>
                {r.sites.map((s, i) => {
                  const z = p.z[i] as number;
                  return (
                    <td key={s} className="num">
                      {(p.centered[i] as number).toFixed(2)}{' '}
                      <span className="share" title={`z = ${z.toFixed(2)}`}>
                        <span
                          className="share-bar"
                          style={{ width: `${Math.max(0, Math.min(100, 25 * z))}%` }}
                        />
                      </span>{' '}
                      <span className="muted small">z {z.toFixed(1)}</span>
                    </td>
                  );
                })}
              </tr>
            ))}
            <tr>
              <th scope="row">random pairs (raw cosine)</th>
              {r.baseline.map((b, i) => (
                <td key={r.sites[i]} className="num muted">
                  {b.mean.toFixed(2)} ± {b.sd.toFixed(2)}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <p className="muted small">Bars: z from 0 to 4.</p>
      {split.length > 0 && (
        <p className="muted small">
          Split into several tokens (represented by their mean):{' '}
          {split.map(([w, t]) => `${w} (${t.tokens.map(show).join(' · ')})`).join(', ')}
        </p>
      )}
      <h3 className="spaced">Nearest neighbours in the token embedding</h3>
      <div className="gen-columns">
        {r.neighbours.map((n) => (
          <div key={n.word}>
            <div className="strong">{n.word}</div>
            {n.multiToken ? (
              <p className="muted small">several tokens: no single embedding</p>
            ) : (
              <table>
                <tbody>
                  {n.neighbours.map((x) => (
                    <tr key={x.token}>
                      <td>
                        <code>{show(x.token)}</code>
                      </td>
                      <td className="num">{x.cosine.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        ))}
      </div>
    </>
  );
}

type SimilarityForm = Omit<SimilarityProbeConfig, 'pairs' | 'contexts' | 'neighbours'> & {
  pairs: string;
  contexts: string;
  neighbours: string;
};
const similarityForm = (c: SimilarityProbeConfig): SimilarityForm => ({
  ...c,
  pairs: c.pairs.map((p) => p.join(' ')).join('\n'),
  contexts: c.contexts.join('\n'),
  neighbours: c.neighbours.join(', '),
});

function SimilarityPanel({ info }: { info: ModelInfo }) {
  const [form, setForm] = useStoredConfig(
    'lab.similarity',
    similarityForm(SIMILARITY_PROBE_DEFAULTS),
  );
  const build = (): SimilarityProbeConfig | string => {
    const pairs = lines(form.pairs).map((l) => l.split(/[\s,/]+/));
    if (pairs.length === 0) return 'add at least one pair';
    const bad = pairs.find((p) => p.length !== 2 || !p.every((w) => /^[A-Za-z']+$/.test(w)));
    if (bad) return `"${bad.join(' ')}": a pair is two words`;
    const contexts = lines(form.contexts);
    if (contexts.length === 0) return 'add at least one context';
    if (contexts.some((c) => !c.includes('{w}'))) return 'every context needs {w} for the word';
    const neighbours = form.neighbours.split(/[\s,]+/).filter(Boolean);
    if (!(form.randomPairs >= 2 && form.baselineWordCount >= 2))
      return 'the baseline needs at least 2 words and 2 pairs';
    return { ...form, pairs: pairs as [string, string][], contexts, neighbours };
  };
  return (
    <Panel
      experiment="lab-similarity"
      info={info}
      build={build}
      call={(config) => modelClient.call('similarityProbe', [config])}
      render={(_, r) => <SimilarityResult r={r} />}
    >
      <p className="muted">
        How similar does the model represent two words, layer by layer? Each word is placed in the
        context sentences ({'{w}'} marks where) and its representation read at every layer. Random
        pairs of the training text's most frequent words are the baseline.
      </p>
      <div className="columns">
        <label className="stacked">
          word pairs (one per line)
          <textarea
            className="prompt"
            rows={5}
            value={form.pairs}
            onChange={(e) => setForm({ ...form, pairs: e.target.value })}
          />
        </label>
        <label className="stacked">
          contexts (one per line)
          <textarea
            className="prompt"
            rows={5}
            value={form.contexts}
            onChange={(e) => setForm({ ...form, contexts: e.target.value })}
          />
        </label>
      </div>
      <div className="controls">
        <label>
          baseline words
          <input
            type="number"
            min={2}
            value={form.baselineWordCount}
            onChange={(e) => setForm({ ...form, baselineWordCount: Number(e.target.value) })}
          />
        </label>
        <label>
          random pairs
          <input
            type="number"
            min={2}
            value={form.randomPairs}
            onChange={(e) => setForm({ ...form, randomPairs: Number(e.target.value) })}
          />
        </label>
        <label>
          neighbours of
          <input
            value={form.neighbours}
            onChange={(e) => setForm({ ...form, neighbours: e.target.value })}
            size={16}
          />
        </label>
      </div>
    </Panel>
  );
}

// --- Records ---

interface LoadedRecord {
  id: string;
  manifest: ExperimentManifest;
  results: unknown;
  report: string | null;
}

async function loadRecord(r: ExperimentRecord): Promise<LoadedRecord> {
  const base = `/api/experiments/${r.experiment}/${r.runId}`;
  const get = async (file: string) => {
    const response = await fetch(`${base}/${file}`);
    if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`);
    return response.text();
  };
  const [manifest, results, report] = await Promise.all([
    get('manifest.json'),
    r.files.includes('results.json') ? get('results.json') : Promise.resolve('null'),
    r.files.includes('report.md') ? get('report.md') : Promise.resolve(null),
  ]);
  return {
    id: `${r.experiment}/${r.runId}`,
    manifest: JSON.parse(manifest) as ExperimentManifest,
    results: JSON.parse(results) as unknown,
    report,
  };
}

const brief = (v: unknown) => {
  const s = JSON.stringify(v) ?? 'undefined';
  return s.length > 80 ? `${s.slice(0, 77)}…` : s;
};

function Differences({ title, a, b }: { title: string; a: unknown; b: unknown }) {
  const diffs = diffResults(a, b, [], 200);
  return (
    <>
      <h3 className="spaced">
        {title}:{' '}
        {diffs.length === 0
          ? 'identical'
          : `${diffs.length}${diffs.length === 200 ? '+' : ''} differences`}
      </h3>
      {diffs.length > 0 && (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>path</th>
                <th>first</th>
                <th>second</th>
              </tr>
            </thead>
            <tbody>
              {diffs.map((d) => (
                <tr key={d.path}>
                  <td>
                    <code>{d.path}</code>
                  </td>
                  <td>
                    <code>{brief(d.expected)}</code>
                  </td>
                  <td>
                    <code>{brief(d.actual)}</code>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

/** A lab record's result, drawn by the same components as a live run. */
function LabResult({ record }: { record: LoadedRecord }) {
  const { experiment, config } = record.manifest;
  if (experiment === 'lab-ablation')
    return (
      <AblationResult
        config={config as AblationProbeConfig}
        r={record.results as AblationProbeResult}
      />
    );
  if (experiment === 'lab-steering')
    return (
      <SteeringResult
        config={config as SteeringProbeConfig}
        r={record.results as SteeringProbeResult}
      />
    );
  if (experiment === 'lab-similarity')
    return <SimilarityResult r={record.results as SimilarityProbeResult} />;
  return null;
}

function RecordView({
  record,
  onOpen,
}: {
  record: LoadedRecord;
  onOpen: (record: LoadedRecord) => void;
}) {
  const m = record.manifest;
  const lab = m.experiment.startsWith('lab-');
  return (
    <div className="card">
      <h2>{record.id}</h2>
      <table className="meta-table">
        <tbody>
          <tr>
            <th scope="row">created</th>
            <td>{m.createdAt}</td>
          </tr>
          <tr>
            <th scope="row">command</th>
            <td>
              <code>{m.command}</code>
            </td>
          </tr>
          {m.checkpoint && (
            <tr>
              <th scope="row">checkpoint</th>
              <td>
                {m.checkpoint.path} (step {m.checkpoint.step ?? '–'}, model{' '}
                <code>{m.checkpoint.modelSha256.slice(0, 12)}</code>)
              </td>
            </tr>
          )}
          {m.dataset && (
            <tr>
              <th scope="row">data</th>
              <td>
                {m.dataset.dir ?? m.dataset.file}{' '}
                <code>{(m.dataset.manifestHash ?? m.dataset.sha256 ?? '').slice(0, 12)}</code>
              </td>
            </tr>
          )}
          <tr>
            <th scope="row">code</th>
            <td>
              <code>{m.git.sha?.slice(0, 10) ?? 'unknown'}</code>
              {m.git.dirty ? ' with uncommitted changes' : ''}
            </td>
          </tr>
          {m.environment && (
            <tr>
              <th scope="row">computed</th>
              <td>
                {m.environment.engine}, {m.environment.backend ?? 'cpu'} matmuls
              </td>
            </tr>
          )}
          <tr>
            <th scope="row">check</th>
            <td>
              <code>pnpm exp rerun experiments/{record.id}</code>
            </td>
          </tr>
        </tbody>
      </table>
      {lab && (
        <div className="row lab-actions">
          <button type="button" onClick={() => onOpen(record)}>
            Open in the form
          </button>
        </div>
      )}
      {lab ? (
        <LabResult record={record} />
      ) : record.report ? (
        <pre className="output report">{record.report}</pre>
      ) : (
        <p className="muted">This record has no report.</p>
      )}
      <details className="spaced">
        <summary>configuration</summary>
        <pre className="output">{toJson(m.config)}</pre>
      </details>
    </div>
  );
}

function Records({ onOpen }: { onOpen: (record: LoadedRecord) => void }) {
  const [list, setList] = useState<ExperimentRecord[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<LoadedRecord | null>(null);
  const [picked, setPicked] = useState<string[]>([]);
  const [compare, setCompare] = useState<[LoadedRecord, LoadedRecord] | null>(null);
  const byId = (id: string) => list?.find((r) => `${r.experiment}/${r.runId}` === id);

  useEffect(() => {
    api.experiments().then(
      (all) => setList(all.filter((r) => r.files.includes('manifest.json'))),
      (e: Error) => setError(e.message),
    );
  }, []);
  // biome-ignore lint/correctness/useExhaustiveDependencies: byId reads the current list
  useEffect(() => {
    setCompare(null);
    if (picked.length !== 2) return;
    const [a, b] = picked.map(byId);
    if (!a || !b) return;
    Promise.all([loadRecord(a), loadRecord(b)]).then(
      ([x, y]) => setCompare([x, y]),
      (e: Error) => setError(e.message),
    );
  }, [picked]);

  const toggle = (id: string) =>
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-2)));

  return (
    <>
      <div className="card">
        <p className="muted">
          Every record in experiments/: the ones saved here and those written by{' '}
          <code>pnpm exp run</code>. Tick two to compare their configurations and results.
        </p>
        {error && <p className="error">{error}</p>}
        {list && (
          <table>
            <thead>
              <tr>
                <th>compare</th>
                <th>experiment</th>
                <th>run</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {list.map((r) => {
                const id = `${r.experiment}/${r.runId}`;
                return (
                  <tr key={id} className={view?.id === id ? 'active' : undefined}>
                    <td>
                      <input
                        type="checkbox"
                        checked={picked.includes(id)}
                        onChange={() => toggle(id)}
                        aria-label={`compare ${id}`}
                      />
                    </td>
                    <td>{r.experiment}</td>
                    <td>
                      <code>{r.runId}</code>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="link"
                        onClick={() =>
                          loadRecord(r).then(setView, (e: Error) => setError(e.message))
                        }
                      >
                        view
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
      {compare && (
        <div className="card">
          <h2>
            {compare[0].id} ↔ {compare[1].id}
          </h2>
          {compare[0].manifest.experiment !== compare[1].manifest.experiment && (
            <p className="note">
              These are different experiments, so most values differ by construction.
            </p>
          )}
          <Differences
            title="Inputs"
            a={{ checkpoint: compare[0].manifest.checkpoint, dataset: compare[0].manifest.dataset }}
            b={{ checkpoint: compare[1].manifest.checkpoint, dataset: compare[1].manifest.dataset }}
          />
          <Differences
            title="Configuration"
            a={compare[0].manifest.config}
            b={compare[1].manifest.config}
          />
          <Differences title="Results" a={compare[0].results} b={compare[1].results} />
        </div>
      )}
      {view && <RecordView record={view} onOpen={onOpen} />}
    </>
  );
}

// --- The view ---

export function ExperimentLab({
  info,
  link,
  onLoadCheckpoint,
}: {
  info: ModelInfo | null;
  link: AblationLink | null;
  onLoadCheckpoint: (path: string) => void;
}) {
  const [tab, setTab] = useStoredConfig<Tab>('lab.experimentTab', 'ablation');
  const [opened, setOpened] = useState(0);

  // biome-ignore lint/correctness/useExhaustiveDependencies: switch to the ablation form for each new link
  useEffect(() => {
    if (!link || link.nonce === followed.tab) return;
    followed.tab = link.nonce;
    setTab('ablation');
  }, [link?.nonce]);

  const open = (record: LoadedRecord) => {
    const m = record.manifest;
    const key = m.experiment.slice('lab-'.length) as 'ablation' | 'steering' | 'similarity';
    const form =
      key === 'ablation'
        ? ablationForm(m.config as AblationProbeConfig)
        : key === 'steering'
          ? steeringForm(m.config as SteeringProbeConfig)
          : similarityForm(m.config as SimilarityProbeConfig);
    localStorage.setItem(`lab.${key}`, JSON.stringify(form));
    const ckpt = m.checkpoint?.path.replace(/^checkpoints\//, '');
    if (ckpt && ckpt !== info?.path) onLoadCheckpoint(ckpt);
    setOpened((n) => n + 1); // remount the panels so they read the stored form
    setTab(key);
  };

  return (
    <section>
      <h1>Experiment Lab</h1>
      <div className="tabs" role="tablist" aria-label="Experiment">
        {TABS.map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={id === tab}
            className={id === tab ? 'tab active' : 'tab'}
            onClick={() => setTab(id)}
          >
            {label}
          </button>
        ))}
      </div>
      {tab === 'records' ? (
        <Records onOpen={open} />
      ) : !info ? (
        <p className="muted">Choose a checkpoint in the top bar first.</p>
      ) : tab === 'ablation' ? (
        <AblationPanel key={opened} info={info} link={link} />
      ) : tab === 'steering' ? (
        <SteeringPanel key={opened} info={info} />
      ) : (
        <SimilarityPanel key={opened} info={info} />
      )}
    </section>
  );
}
