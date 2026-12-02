/**
 * Tokenizer and scaling study on the Gutenberg corpus (issue 903, spec §10).
 *
 * Every run trains on the same 5.0M-token budget (scripts/corpus-runs.sh).
 * This experiment evaluates each run's final checkpoint on the whole
 * validation split (six held-out books) and reports the loss in bits per
 * byte of text, which compares across vocabularies where nats per token
 * cannot: a larger vocabulary spends fewer tokens on the same text.
 *
 * Inputs (verified on rerun): each run's metrics.jsonl and final checkpoint, by hash.
 */
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { noGrad } from '../../autograd/graph';
import { modelFromCheckpoint } from '../../io/checkpoint';
import { countParams, estimateFlops, type ModelConfig } from '../../model/config';
import type { Tensor } from '../../tensor/tensor';
import { END_OF_TEXT, type Tokenizer } from '../../tokenizer/tokenizer';
import { evalBatches } from '../../training/batching';
import type { EvalRecord, TrainStepRecord } from '../../training/metrics';
import { listCheckpoints, loadCheckpoint } from '../fs-checkpoint';
import { type LoadedDataset, loadDataset, sha256 } from '../fs-dataset';
import { type ExperimentContext, InputError, type Runner } from './framework';

const defaults = {
  /** The tokenizer study: the same model with three vocabularies. */
  tokenizerRuns: ['gb-2k-L4-d128', 'gb-4k-L4-d128', 'gb-8k-L4-d128'],
  /** The scaling study (vocabulary 4k): layers at d_model 128, then width at 4 layers. */
  depthRuns: ['gb-4k-L2-d128', 'gb-4k-L4-d128', 'gb-4k-L6-d128'],
  widthRuns: ['gb-4k-L4-d64', 'gb-4k-L4-d128', 'gb-4k-L4-d192'],
  evalBatchSize: 16,
};
type Config = typeof defaults;

const LN2 = Math.log(2);
const r = (v: number, d = 4) => Number(v.toFixed(d));

interface RunInput {
  run: string;
  metricsSha256: string;
  checkpoint: string;
  modelSha256: string;
}

interface RunResult {
  run: string;
  vocab: number;
  layers: number;
  dModel: number;
  params: number;
  nonEmbeddingParams: number;
  trainingFlops: number;
  tokens: number;
  trainingSeconds: number;
  tokensPerSecond: number;
  valTokens: number;
  valBytes: number;
  bytesPerToken: number;
  valLoss: number;
  bitsPerToken: number;
  bitsPerByte: number;
  finalTrainLoss: number;
  curve: { step: number; tokens: number; bitsPerByte: number }[];
}

interface Results {
  units: string;
  validation: { books: number; note: string };
  runs: RunResult[];
  tokenizer: Pick<
    RunResult,
    'run' | 'vocab' | 'params' | 'bytesPerToken' | 'valLoss' | 'bitsPerByte'
  >[];
  depth: Pick<RunResult, 'run' | 'layers' | 'params' | 'trainingFlops' | 'bitsPerByte'>[];
  width: Pick<RunResult, 'run' | 'dModel' | 'params' | 'trainingFlops' | 'bitsPerByte'>[];
}

/** UTF-8 bytes of decoded tokens, not counting the <|endoftext|> markers between books. */
function textBytes(tokenizer: Tokenizer, ids: ArrayLike<number>): number {
  const text = tokenizer.decode(Array.from(ids)).split(END_OF_TEXT).join('');
  return new TextEncoder().encode(text).length;
}

async function compute(
  ctx: ExperimentContext,
  config: Config,
): Promise<{ results: Results; inputs: { runs: RunInput[] }; files: Record<string, string> }> {
  const { root } = ctx;
  const names = [...new Set([...config.tokenizerRuns, ...config.depthRuns, ...config.widthRuns])];
  const expected = (ctx.expectedInputs?.runs ?? []) as RunInput[];
  const datasets = new Map<string, { data: LoadedDataset; valBytes: number; curveBytes: number }>();
  const inputs: RunInput[] = [];
  const runs: RunResult[] = [];

  for (const name of names) {
    const runDir = join(root, 'runs', name);
    if (!existsSync(join(runDir, 'metrics.jsonl')))
      throw new InputError(`runs/${name} not found: train it with bash scripts/corpus-runs.sh`);
    const metricsText = await readFile(join(runDir, 'metrics.jsonl'), 'utf8');
    const runConfig = JSON.parse(await readFile(join(runDir, 'config.json'), 'utf8'));
    const steps = runConfig.train.steps as number;
    const ckptName = (await listCheckpoints(join(root, 'checkpoints', name))).at(-1);
    if (!ckptName) throw new InputError(`checkpoints/${name} has no checkpoint`);
    const ckptDir = join(root, 'checkpoints', name, ckptName);
    const modelSha256 = sha256(await readFile(join(ckptDir, 'model.safetensors')));
    const want = expected.find((e) => e.run === name);
    if (want && (want.metricsSha256 !== sha256(metricsText) || want.modelSha256 !== modelSha256))
      throw new InputError(
        `run ${name} has changed since the record was made (metrics or checkpoint)`,
      );
    const ckpt = await loadCheckpoint(ckptDir, { optimizer: false });
    if (ckpt.meta.training?.step !== steps)
      throw new InputError(
        `run ${name} is not finished (checkpoint at step ${ckpt.meta.training?.step} of ${steps})`,
      );
    inputs.push({
      run: name,
      metricsSha256: sha256(metricsText),
      checkpoint: ckptName,
      modelSha256,
    });

    const dir = runConfig.data.dir as string;
    let ds = datasets.get(dir);
    if (!ds) {
      const data = await loadDataset(join(root, dir));
      if (data.manifestHash !== runConfig.data.manifestHash)
        throw new InputError(`${dir} is not the dataset run ${name} was trained on`);
      // Training evaluated the first evalBatches × batch × T validation tokens (targets 1…n).
      const curveTokens =
        runConfig.train.evalBatches * runConfig.train.batchSize * runConfig.train.seqLen;
      ds = {
        data,
        valBytes: textBytes(data.tokenizer, data.val),
        curveBytes: textBytes(data.tokenizer, data.val.subarray(1, curveTokens + 1)),
      };
      datasets.set(dir, ds);
    }
    const { data, valBytes, curveBytes } = ds;
    const curveTokens =
      runConfig.train.evalBatches * runConfig.train.batchSize * runConfig.train.seqLen;

    ctx.log(`${name}: evaluating ${data.val.length.toLocaleString('en')} validation tokens…`);
    const model = modelFromCheckpoint(ckpt);
    let sum = 0;
    let n = 0;
    noGrad(() => {
      for (const batch of evalBatches(data.val, config.evalBatchSize, model.config.nCtx)) {
        const { loss } = model.forward(batch.inputs, {
          B: batch.batchSize,
          T: batch.seqLen,
          targets: batch.targets,
        });
        sum += (loss as Tensor).item() * batch.batchSize * batch.seqLen;
        n += batch.batchSize * batch.seqLen;
      }
    });
    const valLoss = sum / n;
    const records = metricsText
      .split('\n')
      .filter((l) => l.trim())
      .map((l) => JSON.parse(l) as TrainStepRecord | EvalRecord);
    const last = records
      .filter((x): x is TrainStepRecord => x.type === 'train')
      .at(-1) as TrainStepRecord;
    const evals = records.filter((x): x is EvalRecord => x.type === 'eval');
    const mc = model.config as ModelConfig;
    const params = countParams(mc);
    const tokensPerStep = runConfig.train.batchSize * runConfig.train.seqLen;
    runs.push({
      run: name,
      vocab: mc.vocabSize,
      layers: mc.nLayer,
      dModel: mc.dModel,
      params,
      nonEmbeddingParams: params - mc.vocabSize * mc.dModel - mc.nCtx * mc.dModel,
      trainingFlops:
        estimateFlops(mc, runConfig.train.batchSize, runConfig.train.seqLen).trainingStep * steps,
      tokens: last.tokensSeen,
      trainingSeconds: r(last.elapsedMs / 1000, 0),
      tokensPerSecond: Math.round(last.tokensSeen / (last.elapsedMs / 1000)),
      valTokens: n,
      valBytes,
      bytesPerToken: r(valBytes / data.val.length, 4),
      valLoss,
      bitsPerToken: valLoss / LN2,
      bitsPerByte: (valLoss / LN2) * (data.val.length / valBytes),
      finalTrainLoss: last.trainLoss,
      /** Training-time evaluations on the first validation tokens (the start of the first held-out book). */
      curve: evals.map((e) => ({
        step: e.step,
        tokens: e.step * tokensPerStep,
        bitsPerByte: r((e.valLoss / LN2) * (curveTokens / curveBytes)),
      })),
    });
  }

  const byName = (name: string) => runs.find((x) => x.run === name) as RunResult;
  const results: Results = {
    units:
      'bitsPerByte: bits per UTF-8 byte of validation text (book separators not counted); valLoss: nats per token',
    validation: {
      books: 6,
      note: 'the whole validation split; the training curves use its first tokens only',
    },
    runs,
    tokenizer: config.tokenizerRuns
      .map(byName)
      .map(({ run, vocab, params, bytesPerToken, valLoss, bitsPerByte }) => ({
        run,
        vocab,
        params,
        bytesPerToken,
        valLoss,
        bitsPerByte,
      })),
    depth: config.depthRuns
      .map(byName)
      .map(({ run, layers, params, trainingFlops, bitsPerByte }) => ({
        run,
        layers,
        params,
        trainingFlops,
        bitsPerByte,
      })),
    width: config.widthRuns
      .map(byName)
      .map(({ run, dModel, params, trainingFlops, bitsPerByte }) => ({
        run,
        dModel,
        params,
        trainingFlops,
        bitsPerByte,
      })),
  };
  return {
    results,
    inputs: { runs: inputs },
    files: {
      'params.svg': scatterChart(results, 'params'),
      'compute.svg': scatterChart(results, 'trainingFlops'),
      'curves.svg': curvesChart(results, config),
    },
  };
}

const STYLE = `<style>
  .bg { fill: #ffffff } .text { fill: #191919 } .muted { fill: #666666 } .grid { stroke: #e6e6e6 } .axis { stroke: #c2c2c2 }
  .s1 { stroke: #257de0; fill: #257de0 } .s2 { stroke: #f47230; fill: #f47230 } .s3 { stroke: #00b894; fill: #00b894 }
  .s4 { stroke: #f2a600; fill: #f2a600 } .s5 { stroke: #ee7fac; fill: #ee7fac } .ring { stroke: #ffffff }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #191919 } .text { fill: #efefef } .muted { fill: #9c9c9c } .grid { stroke: #333333 } .axis { stroke: #474747 }
    .s1 { stroke: #338ced; fill: #338ced } .s2 { stroke: #e76624; fill: #e76624 } .s3 { stroke: #00a888; fill: #00a888 }
    .s4 { stroke: #d28e05; fill: #d28e05 } .s5 { stroke: #e24d8b; fill: #e24d8b } .ring { stroke: #191919 }
  }
</style>`;

/** About five round ticks over [lo, hi]. */
function ticks(lo: number, hi: number): number[] {
  const raw = (hi - lo) / 5;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 2.5, 5, 10].find((f) => f * pow >= raw) as number) * pow;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step)
    out.push(Number(v.toPrecision(10)));
  return out;
}

/** 2 significant digits with an SI suffix: 500k, 1.3M, 35T. */
const fmtSI = (v: number) => {
  const [div, unit] =
    v >= 1e12 ? [1e12, 'T'] : v >= 1e9 ? [1e9, 'G'] : v >= 1e6 ? [1e6, 'M'] : [1e3, 'k'];
  return `${Number((v / div).toPrecision(2))}${unit}`;
};

/** Bits per byte against parameters or training FLOPs (log x), one line per axis of the scaling study. */
export function scatterChart(res: Results, key: 'params' | 'trainingFlops'): string {
  const W = 640;
  const H = 360;
  const m = { left: 60, right: 24, top: 40, bottom: 48 };
  const series = [
    {
      cls: 's1',
      name: 'more layers (d_model 128)',
      // below left, clear of the width line that runs above it
      below: true,
      pts: res.depth.map((p) => ({
        run: p.run,
        x: p[key],
        y: p.bitsPerByte,
        label: `${p.layers} layers`,
      })),
    },
    {
      cls: 's2',
      name: 'wider (4 layers)',
      below: false,
      pts: res.width.map((p) => ({
        run: p.run,
        x: p[key],
        y: p.bitsPerByte,
        label: `d ${p.dModel}`,
      })),
    },
  ];
  // A run in both series (the 4-layer, d_model 128 baseline) gets one label naming both.
  const depthRuns = new Map(res.depth.map((p) => [p.run, p.layers]));
  const shared = new Set(res.width.map((p) => p.run).filter((r) => depthRuns.has(r)));
  const labelOf = (s: (typeof series)[number], p: (typeof series)[number]['pts'][number]) =>
    shared.has(p.run) ? (s.below ? null : `${depthRuns.get(p.run)} layers, ${p.label}`) : p.label;
  const labelAt = (below: boolean, px: number, py: number) =>
    below
      ? `x="${(px - 8).toFixed(1)}" y="${(py + 18).toFixed(1)}" text-anchor="end"`
      : `x="${(px + 8).toFixed(1)}" y="${(py - 8).toFixed(1)}"`;
  const xs = series.flatMap((s) => s.pts.map((p) => p.x));
  const ys = series.flatMap((s) => s.pts.map((p) => p.y));
  const [x0, x1] = [Math.log10(Math.min(...xs)) - 0.08, Math.log10(Math.max(...xs)) + 0.08];
  const pad = (Math.max(...ys) - Math.min(...ys)) * 0.15 || 0.05;
  const [y0, y1] = [Math.min(...ys) - pad, Math.max(...ys) + pad];
  const x = (v: number) => m.left + ((Math.log10(v) - x0) / (x1 - x0)) * (W - m.left - m.right);
  const y = (v: number) => m.top + ((y1 - v) / (y1 - y0)) * (H - m.top - m.bottom);
  const xTicks: number[] = [];
  for (let e = Math.floor(x0); e <= Math.ceil(x1); e++)
    for (const f of [1, 2, 5]) {
      const v = f * 10 ** e;
      if (Math.log10(v) >= x0 && Math.log10(v) <= x1) xTicks.push(v);
    }
  const title = key === 'params' ? 'parameters' : 'training compute (FLOPs)';
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="system-ui, -apple-system, sans-serif" font-size="12" role="img" aria-label="Validation bits per byte against ${title}">
${STYLE}
<rect class="bg" width="${W}" height="${H}"/>
${ticks(y0, y1)
  .map(
    (t) =>
      `<line class="grid" x1="${m.left}" x2="${W - m.right}" y1="${y(t)}" y2="${y(t)}"/><text class="muted" x="${m.left - 8}" y="${y(t) + 4}" text-anchor="end">${t.toFixed(2)}</text>`,
  )
  .join('\n')}
${xTicks.map((t) => `<text class="muted" x="${x(t)}" y="${H - m.bottom + 18}" text-anchor="middle">${fmtSI(t)}</text>`).join('\n')}
<line class="axis" x1="${m.left}" x2="${W - m.right}" y1="${H - m.bottom}" y2="${H - m.bottom}"/>
<text class="muted" x="${(m.left + W - m.right) / 2}" y="${H - 8}" text-anchor="middle">${title} (log scale)</text>
<text class="muted" x="14" y="${(m.top + H - m.bottom) / 2}" text-anchor="middle" transform="rotate(-90 14 ${(m.top + H - m.bottom) / 2})">validation bits per byte</text>
${series
  .map(
    (
      s,
    ) => `<path class="${s.cls}" d="${s.pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join('')}" style="fill:none" stroke-width="2"/>
${s.pts
  .map((p) => {
    const label = labelOf(s, p);
    return `<circle class="${s.cls} ring" cx="${x(p.x).toFixed(1)}" cy="${y(p.y).toFixed(1)}" r="5" stroke-width="2"><title>${p.run}: ${p.y.toFixed(4)} bits/byte, ${fmtSI(p.x)}</title></circle>${label ? `<text class="text" ${labelAt(s.below && !shared.has(p.run), x(p.x), y(p.y))}>${label}</text>` : ''}`;
  })
  .join('\n')}`,
  )
  .join('\n')}
<g transform="translate(${m.left},16)">
${series.map((s, i) => `<line class="${s.cls}" x1="${i * 210}" x2="${i * 210 + 18}" y1="0" y2="0" stroke-width="2"/><text class="text" x="${i * 210 + 24}" y="4">${s.name}</text>`).join('\n')}
</g>
</svg>
`;
}

/** Validation bits per byte during training: tokenizer runs, then scaling runs (small multiples). */
export function curvesChart(res: Results, config: Config): string {
  const W = 640;
  const panelH = 280;
  const m = { left: 60, right: 120, top: 34, bottom: 40 };
  const byName = (n: string) => res.runs.find((x) => x.run === n) as Results['runs'][number];
  const panels = [
    {
      title: 'Tokenizer (4 layers, d_model 128)',
      runs: config.tokenizerRuns.map(byName),
      label: (x: Results['runs'][number]) => `vocab ${x.vocab / 1000}k`,
    },
    {
      title: 'Scaling (vocabulary 4k)',
      runs: [...new Set([...config.depthRuns, ...config.widthRuns])].map(byName),
      label: (x: Results['runs'][number]) => `L${x.layers} d${x.dModel}`,
    },
  ];
  const all = res.runs.flatMap((x) => x.curve.filter((p) => p.step > 0));
  const maxTokens = Math.max(...all.map((p) => p.tokens));
  const ysAll = all.map((p) => p.bitsPerByte);
  const [y0, y1] = [
    Math.min(...ysAll) - 0.05,
    Math.min(Math.max(...ysAll), Math.min(...ysAll) + 1.6),
  ];
  const x = (t: number) => m.left + (t / maxTokens) * (W - m.left - m.right);
  const H = panels.length * panelH;
  const out: string[] = [];
  panels.forEach((panel, pi) => {
    const top = pi * panelH + m.top;
    const bottom = (pi + 1) * panelH - m.bottom;
    const y = (v: number) => top + ((y1 - Math.min(v, y1)) / (y1 - y0)) * (bottom - top);
    out.push(
      `<text class="text" x="${m.left}" y="${top - 14}" font-weight="600">${panel.title}</text>`,
    );
    out.push(
      ...ticks(y0, y1).map(
        (t) =>
          `<line class="grid" x1="${m.left}" x2="${W - m.right}" y1="${y(t)}" y2="${y(t)}"/><text class="muted" x="${m.left - 8}" y="${y(t) + 4}" text-anchor="end">${t.toFixed(1)}</text>`,
      ),
    );
    out.push(
      `<line class="axis" x1="${m.left}" x2="${W - m.right}" y1="${bottom}" y2="${bottom}"/>`,
    );
    out.push(
      ...[0, 1e6, 2e6, 3e6, 4e6, 5e6]
        .filter((t) => t <= maxTokens)
        .map(
          (t) =>
            `<text class="muted" x="${x(t)}" y="${bottom + 16}" text-anchor="middle">${t ? `${t / 1e6}M` : 0}</text>`,
        ),
    );
    const ends: { y: number; label: string; cls: string }[] = [];
    panel.runs.forEach((run, i) => {
      const cls = `s${i + 1}`;
      const pts = run.curve.filter((p) => p.step > 0);
      out.push(
        `<path class="${cls}" d="${pts.map((p, j) => `${j ? 'L' : 'M'}${x(p.tokens).toFixed(1)},${y(p.bitsPerByte).toFixed(1)}`).join('')}" style="fill:none" stroke-width="2"><title>${panel.label(run)}</title></path>`,
      );
      const lastPt = pts.at(-1) as { tokens: number; bitsPerByte: number };
      ends.push({
        y: y(lastPt.bitsPerByte),
        label: `${panel.label(run)} ${lastPt.bitsPerByte.toFixed(2)}`,
        cls,
      });
    });
    // End labels, nudged apart.
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) {
      const prev = ends[i - 1] as { y: number };
      const cur = ends[i] as { y: number };
      if (cur.y - prev.y < 13) cur.y = prev.y + 13;
    }
    for (const e of ends)
      out.push(
        `<circle class="${e.cls}" cx="${W - m.right + 6}" cy="${e.y - 4}" r="4"/><text class="text" x="${W - m.right + 14}" y="${e.y}">${e.label}</text>`,
      );
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H + 20}" width="${W}" height="${H + 20}" font-family="system-ui, -apple-system, sans-serif" font-size="12" role="img" aria-label="Validation bits per byte during training">
${STYLE}
<rect class="bg" width="${W}" height="${H + 20}"/>
${out.join('\n')}
<text class="muted" x="${(m.left + W - m.right) / 2}" y="${H + 10}" text-anchor="middle">training tokens · bits per byte on the first validation tokens (the start of the first held-out book)</text>
</svg>
`;
}

function report(res: Results): string {
  const fmtInt = (v: number) => v.toLocaleString('en');
  const t = res.tokenizer;
  const runRow = (x: Results['runs'][number]) =>
    `| ${x.run} | ${x.vocab / 1000}k | ${x.layers} | ${x.dModel} | ${fmtInt(x.params)} | ${fmtInt(x.nonEmbeddingParams)} | ${fmtSI(x.trainingFlops)} | ${(x.trainingSeconds / 60).toFixed(0)} min | ${x.valLoss.toFixed(4)} | **${x.bitsPerByte.toFixed(4)}** |`;
  return [
    '# Tokenizer and scaling study on the Gutenberg corpus',
    '',
    `Every run: 5.0M training tokens (2,442 steps of 16 × 128), the Shakespeare baseline's hyperparameters, the WebAssembly SIMD backend (scripts/corpus-runs.sh). The corpus: 62 public-domain books from Project Gutenberg (scripts/corpus/gutenberg.json); 56 train, 6 held out for validation (detective, novel, children's, science fiction, play, essays).`,
    '',
    'The final checkpoint of each run is evaluated on the whole validation split. Loss is given in **bits per byte** of validation text, comparable across vocabularies (nats per token are not: a larger vocabulary spends fewer tokens on the same text).',
    '',
    '## All runs',
    '',
    '| run | vocab | layers | d_model | params | non-embedding | training FLOPs | time | val loss (nats/token) | bits/byte |',
    '|---|---|---|---|---|---|---|---|---|---|',
    ...res.runs.map(runRow),
    '',
    '## Tokenizer: 2k, 4k and 8k vocabulary at the same model',
    '',
    '| vocab | bytes per token | params | nats/token | bits/byte |',
    '|---|---|---|---|---|',
    ...t.map(
      (x) =>
        `| ${x.vocab / 1000}k | ${x.bytesPerToken.toFixed(2)} | ${fmtInt(x.params)} | ${x.valLoss.toFixed(4)} | **${x.bitsPerByte.toFixed(4)}** |`,
    ),
    '',
    'Note: the context window is 128 *tokens*, so a larger vocabulary also sees more text per prediction; and a larger vocabulary has more embedding parameters (the model is otherwise identical).',
    '',
    '## Scaling: depth and width at vocabulary 4k',
    '',
    '![bits per byte against parameters](params.svg)',
    '',
    '![bits per byte against training compute](compute.svg)',
    '',
    '| | params | training FLOPs | bits/byte |',
    '|---|---|---|---|',
    ...res.depth.map(
      (x) =>
        `| ${x.layers} layers, d_model 128 | ${fmtInt(x.params)} | ${fmtSI(x.trainingFlops)} | ${x.bitsPerByte.toFixed(4)} |`,
    ),
    ...res.width
      .filter((x) => x.dModel !== 128)
      .map(
        (x) =>
          `| 4 layers, d_model ${x.dModel} | ${fmtInt(x.params)} | ${fmtSI(x.trainingFlops)} | ${x.bitsPerByte.toFixed(4)} |`,
      ),
    '',
    '## During training',
    '',
    '![validation bits per byte during training](curves.svg)',
    '',
    'Curves use the evaluations made during training, on the first validation tokens only (the start of the first held-out book), so they are noisier and not on the same text as the tables.',
    '',
    '## Observations',
    '',
    '(To be written after reading the tables.)',
    '',
  ].join('\n');
}

async function run(ctx: ExperimentContext, config: Config) {
  const out = await compute(ctx, config);
  return { ...out, report: () => report(out.results) };
}

export const corpusStudy: Runner<Config> = {
  name: 'corpus-study',
  description:
    'Tokenizer (2k/4k/8k) and scaling (depth, width) study on the Gutenberg corpus, in bits per byte (903)',
  needs: { checkpoint: false, dataset: 'none' },
  defaults,
  volatile: [],
  compareFiles: ['params.svg', 'compute.svg', 'curves.svg'],
  useWorkers: true,
  run,
};
