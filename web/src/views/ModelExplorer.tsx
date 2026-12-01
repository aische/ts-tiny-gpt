import { useState } from 'react';
import { modelClient } from '../lab';
import type { ModelInfo } from '../worker/service';

const fmt = (n: number) => n.toLocaleString('en');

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

function NextTokens() {
  const [text, setText] = useState('ROMEO:\n');
  const [result, setResult] = useState<{ token: string; prob: number }[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const run = () => {
    setError(null);
    modelClient
      .call('nextTokens', [text, 10])
      .then(setResult)
      .catch((e: Error) => setError(e.message));
  };
  return (
    <div className="card">
      <h2>Next token</h2>
      <p className="muted">
        The model's ten most likely continuations (one forward pass in the worker).
      </p>
      <div className="row">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={2}
          aria-label="Text"
        />
        <button type="button" onClick={run}>
          Predict
        </button>
      </div>
      {error && <p className="error">{error}</p>}
      {result && (
        <table>
          <thead>
            <tr>
              <th>token</th>
              <th className="num">probability</th>
            </tr>
          </thead>
          <tbody>
            {result.map((r) => (
              <tr key={r.token}>
                <td>
                  <code>{JSON.stringify(r.token)}</code>
                </td>
                <td className="num">{(r.prob * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

export function ModelExplorer({ info }: { info: ModelInfo | null }) {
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
      </div>
      <div className="columns">
        <div className="card">
          <h2>Configuration</h2>
          <table>
            <tbody>
              {[
                ['vocabulary', config.vocabSize],
                ['context length', config.nCtx],
                ['d_model', config.dModel],
                ['heads', config.nHead],
                ['d_head', config.dModel / config.nHead],
                ['layers', config.nLayer],
                ['d_ff (MLP neurons per layer)', config.dFF],
              ].map(([k, v]) => (
                <tr key={k}>
                  <th scope="row">{k}</th>
                  <td className="num">{fmt(v as number)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="card">
          <h2>Parameters by part</h2>
          <table>
            <thead>
              <tr>
                <th>part</th>
                <th className="num">parameters</th>
                <th className="num">share</th>
              </tr>
            </thead>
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
      <NextTokens />
      <details className="card">
        <summary>All {info.paramTable.length} parameter tensors</summary>
        <table>
          <thead>
            <tr>
              <th>name</th>
              <th>shape</th>
              <th className="num">values</th>
            </tr>
          </thead>
          <tbody>
            {info.paramTable.map((p) => (
              <tr key={p.name}>
                <td>
                  <code>{p.name}</code>
                </td>
                <td>[{p.shape.join(', ')}]</td>
                <td className="num">{fmt(p.numel)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  );
}
