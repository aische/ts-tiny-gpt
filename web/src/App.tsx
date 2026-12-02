import { useCallback, useEffect, useState } from 'react';
import { api, type RunCheckpoints } from './api';
import { modelClient } from './lab';
import { AttentionExplorer } from './views/AttentionExplorer';
import { type AblationLink, ExperimentLab } from './views/ExperimentLab';
import { ModelExplorer } from './views/ModelExplorer';
import { NeuronExplorer } from './views/NeuronExplorer';
import { RunComparison } from './views/RunComparison';
import { type GenerationLink, TextGeneration } from './views/TextGeneration';
import { TrainingDashboard } from './views/TrainingDashboard';
import type { ModelInfo } from './worker/service';

/** The six sections of spec §11, and Run Comparison (904). */
const SECTIONS = [
  { id: 'model', label: 'Model Explorer' },
  { id: 'generate', label: 'Text Generation' },
  { id: 'attention', label: 'Attention Explorer' },
  { id: 'neurons', label: 'Neuron Explorer' },
  { id: 'training', label: 'Training Dashboard' },
  { id: 'compare', label: 'Run Comparison' },
  { id: 'experiments', label: 'Experiment Lab' },
] as const;
type SectionId = (typeof SECTIONS)[number]['id'];

type Theme = 'system' | 'light' | 'dark';
const THEMES: Theme[] = ['system', 'light', 'dark'];

function useStored<T extends string>(key: string, fallback: T): [T, (value: T) => void] {
  const [value, setValue] = useState<T>(() => (localStorage.getItem(key) as T | null) ?? fallback);
  const set = useCallback(
    (v: T) => {
      localStorage.setItem(key, v);
      setValue(v);
    },
    [key],
  );
  return [value, set];
}

/**
 * The longest gap between animation frames in the last second: how long the
 * main thread was blocked. Stays near 16 ms while the worker computes.
 */
function useFrameGap(): number {
  const [gap, setGap] = useState(0);
  useEffect(() => {
    let last = performance.now();
    let max = 0;
    let frame = requestAnimationFrame(function tick(now) {
      max = Math.max(max, now - last);
      last = now;
      frame = requestAnimationFrame(tick);
    });
    const timer = setInterval(() => {
      setGap(max);
      max = 0;
    }, 1000);
    return () => {
      cancelAnimationFrame(frame);
      clearInterval(timer);
    };
  }, []);
  return gap;
}

export function App() {
  const [section, setSection] = useStored<SectionId>('lab.section', 'model');
  const [theme, setTheme] = useStored<Theme>('lab.theme', 'system');
  const [stored, setStored] = useStored<string>('lab.checkpoint', '');
  const [runs, setRuns] = useState<RunCheckpoints[] | null>(null);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [status, setStatus] = useState<{ kind: 'idle' | 'loading' | 'error'; message?: string }>({
    kind: 'idle',
  });
  const frameGap = useFrameGap();
  const [labLink, setLabLink] = useState<AblationLink | null>(null);
  const [genLink, setGenLink] = useState<GenerationLink | null>(null);
  const ablate = (link: Omit<AblationLink, 'nonce'>) => {
    setLabLink({ ...link, nonce: (labLink?.nonce ?? 0) + 1 });
    setSection('experiments');
  };

  useEffect(() => {
    if (theme === 'system') delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    api
      .checkpoints()
      .then(setRuns)
      .catch((e: Error) => setStatus({ kind: 'error', message: e.message }));
  }, []);

  const load = useCallback(
    (path: string) => {
      setStored(path);
      if (!path) return;
      setStatus({ kind: 'loading', message: path });
      modelClient
        .call('load', [path])
        .then((result) => {
          setInfo(result);
          setStatus({ kind: 'idle' });
        })
        .catch((e: Error) => setStatus({ kind: 'error', message: e.message }));
    },
    [setStored],
  );

  // Reload the checkpoint chosen last time, if it still exists.
  useEffect(() => {
    if (runs && stored && !info && runs.some((r) => r.checkpoints.some((c) => c.path === stored))) {
      load(stored);
    }
  }, [runs, stored, info, load]);

  const current = SECTIONS.find((s) => s.id === section) ?? SECTIONS[0];

  return (
    <div className="shell">
      <nav className="sidebar" aria-label="Sections">
        <div className="brand">TinyGPT Lab</div>
        {SECTIONS.map((s) => (
          <button
            key={s.id}
            type="button"
            className={s.id === section ? 'nav active' : 'nav'}
            aria-current={s.id === section ? 'page' : undefined}
            onClick={() => setSection(s.id)}
          >
            {s.label}
          </button>
        ))}
        <div className="sidebar-foot">
          <label>
            Theme{' '}
            <select value={theme} onChange={(e) => setTheme(e.target.value as Theme)}>
              {THEMES.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </label>
        </div>
      </nav>
      <div className="main">
        <header className="topbar">
          <label className="checkpoint">
            Checkpoint{' '}
            <select value={stored} onChange={(e) => load(e.target.value)} disabled={!runs}>
              <option value="">
                {runs ? (runs.length ? 'choose…' : 'no checkpoints found') : 'loading…'}
              </option>
              {runs?.map((r) => (
                <optgroup key={r.run} label={r.run}>
                  {r.checkpoints.map((c) => (
                    <option key={c.path} value={c.path}>
                      {c.name}
                      {c.valLoss !== null ? ` · val ${c.valLoss.toFixed(2)}` : ''}
                      {r.latest === c.name ? ' · latest' : ''}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>
          <span className="status" role="status">
            {status.kind === 'loading' && `loading ${status.message}…`}
            {status.kind === 'error' && <span className="error">{status.message}</span>}
            {status.kind === 'idle' && info && `${info.params.toLocaleString('en')} parameters`}
          </span>
          <span
            className="frame-gap"
            title="Longest pause between frames in the last second: the main thread stays free while the model runs in its worker"
          >
            UI frame gap {Math.round(frameGap)} ms
          </span>
        </header>
        <main className="content">
          {current.id === 'model' ? (
            <ModelExplorer info={info} />
          ) : current.id === 'generate' ? (
            <TextGeneration info={info} runs={runs} link={genLink} />
          ) : current.id === 'attention' ? (
            <AttentionExplorer
              info={info}
              onAblateHead={(layer, head, prompt) =>
                ablate({ layer, component: 'heads', index: head, prompt })
              }
            />
          ) : current.id === 'neurons' ? (
            <NeuronExplorer
              info={info}
              onLoadCheckpoint={load}
              onAblate={(layer, neuron) => ablate({ layer, component: 'neurons', index: neuron })}
            />
          ) : current.id === 'training' ? (
            <TrainingDashboard
              onOpen={(path, target) => {
                load(path);
                setSection(target);
              }}
            />
          ) : current.id === 'compare' ? (
            <RunComparison
              onCompareGenerations={(paths) => {
                if (paths[0]) load(paths[0]);
                setGenLink({ paths, nonce: (genLink?.nonce ?? 0) + 1 });
                setSection('generate');
              }}
            />
          ) : (
            <ExperimentLab info={info} link={labLink} onLoadCheckpoint={load} />
          )}
        </main>
      </div>
    </div>
  );
}
