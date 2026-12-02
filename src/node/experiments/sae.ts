/**
 * Sparse autoencoder on one layer's MLP activations (spec §9.7, issue 901).
 *
 * Collects the activations of a sample of the training split, trains an
 * SAE, evaluates it on the validation split (reconstruction, sparsity, dead
 * features, the next-token loss it recovers when spliced into the model),
 * sweeps its features over the validation split like the neuron sweep, and
 * compares features with the layer's single neurons.
 *
 * Files: sae.safetensors (the weights), features.safetensors + features.json
 * (the feature sweep, read by the Neuron Explorer). Both are gitignored;
 * `pnpm exp rerun --restore` regenerates them.
 */
import { encodeSweep } from '../../interp/neuron-store';
import { context, type NeuronSweep, neuronIndex, rankTokens, sweep } from '../../interp/neurons';
import {
  collectActivations,
  evaluateSae,
  lossRecovered,
  SparseAutoencoder,
  type TrainLog,
  trainSae,
} from '../../interp/sae';
import { Rng } from '../../util/rng';
import type { ExperimentContext, Runner } from './framework';

const defaults = {
  layer: 3,
  /** Features per neuron (m = expansion · d_ff). */
  expansion: 4,
  /** Training sample: about this many training-split tokens, spread over the whole split. */
  trainTokens: 150_000,
  epochs: 6,
  batchSize: 1024,
  lr: 1e-2,
  /** L1 coefficient λ (inputs scaled to mean squared norm d_ff). */
  l1: 1,
  /** Fractions of training at which dead features are resampled. */
  resampleAt: [0.2, 0.4, 0.6],
  seed: 'sae',
  /** Context every counted token gets in its window (as in the neuron sweep). */
  minContext: 32,
  /** Validation windows (8 × context each) for the loss-recovered measurement. */
  lossBatches: 8,
  topK: 20,
  /** Randomly chosen features and neurons described side by side in the report. */
  examples: 8,
  /** A neuron compared with the features that write most to it (L3N264: speaker names, 705/802). */
  caseNeuron: 264,
};
type Config = typeof defaults;

const r = (v: number, d = 4) => Number(v.toFixed(d));

/**
 * Token purity of a unit: the share of its top activations that fall on the
 * single most common token among them (1 = fires only on one token).
 */
function purity(
  s: NeuronSweep,
  layer: number,
  unit: number,
  tokens: ArrayLike<number>,
): number | null {
  const i = neuronIndex(s, layer, unit);
  const counts = new Map<number, number>();
  let n = 0;
  for (let j = 0; j < s.topK; j++) {
    const pos = s.topPositions[i * s.topK + j] as number;
    if (pos < 0 || !((s.topValues[i * s.topK + j] as number) > 0)) continue;
    const t = tokens[pos] as number;
    counts.set(t, (counts.get(t) ?? 0) + 1);
    n++;
  }
  if (n < s.topK) return null; // fires on fewer than topK tokens: no comparison
  return Math.max(...counts.values()) / n;
}

function summarize(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  const q = (p: number) =>
    sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))] as number;
  return {
    units: values.length,
    mean: r(values.reduce((a, b) => a + b, 0) / values.length, 3),
    median: r(q(0.5), 3),
    /** Share of units whose top activations are at least 90% one token. */
    atLeast90: r(values.filter((v) => v >= 0.9).length / values.length, 3),
    /** Share of units whose top activations are at most half one token. */
    atMost50: r(values.filter((v) => v <= 0.5).length / values.length, 3),
  };
}

async function compute(ctx: ExperimentContext, config: Config) {
  const ckpt = ctx.checkpoint as NonNullable<ExperimentContext['checkpoint']>;
  const { model } = ckpt;
  const ds = ctx.dataset as NonNullable<ExperimentContext['dataset']>;
  const { tokenizer, train, val } = ds.data;
  const { layer } = config;
  const dFF = model.config.dFF;
  const m = config.expansion * dFF;
  const t0 = performance.now();
  const seconds = () => r((performance.now() - t0) / 1000, 1);

  ctx.log(`collecting layer-${layer} MLP activations from ~${config.trainTokens} training tokens…`);
  const trainAct = collectActivations(model, train, layer, {
    maxTokens: config.trainTokens,
    minContext: config.minContext,
  });
  ctx.log(`${trainAct.rows} rows; training an SAE with ${m} features…`);
  const sae = new SparseAutoencoder(dFF, m);
  sae.initialize(trainAct.data, trainAct.rows, config.seed);
  const log: TrainLog[] = trainSae(sae, trainAct.data, trainAct.rows, {
    epochs: config.epochs,
    batchSize: config.batchSize,
    lr: config.lr,
    l1: config.l1,
    seed: config.seed,
    resampleAt: config.resampleAt,
    logEvery: 25,
    onLog: (e) => {
      if (e.step % 100 === 0 || e.step === e.steps)
        ctx.log(
          `step ${e.step}/${e.steps}: mse ${e.mse.toFixed(1)}, L0 ${e.l0.toFixed(1)}, variance explained ${e.fve.toFixed(3)}`,
        );
    },
  });
  const trainSeconds = seconds();

  ctx.log('evaluating on the validation split…');
  const valAct = collectActivations(model, val, layer, { minContext: config.minContext });
  const ev = evaluateSae(sae, valAct.data, valAct.rows);
  const means = new Float64Array(dFF);
  for (let i = 0; i < valAct.rows * dFF; i++)
    means[i % dFF] = (means[i % dFF] as number) + (valAct.data[i] as number) / valAct.rows;
  const loss = lossRecovered(model, val, sae, layer, means, { maxBatches: config.lossBatches });
  // Firing frequency: how many features fire how often (log-spaced bands).
  const bands = [
    ['never', (f: number) => f === 0],
    ['< 0.01%', (f: number) => f > 0 && f < 1e-4],
    ['0.01–0.1%', (f: number) => f >= 1e-4 && f < 1e-3],
    ['0.1–1%', (f: number) => f >= 1e-3 && f < 1e-2],
    ['1–10%', (f: number) => f >= 1e-2 && f < 0.1],
    ['≥ 10%', (f: number) => f >= 0.1],
  ] as const;
  const frequency = bands.map(([band, test]) => ({
    band,
    features: Array.from(ev.frequency).filter(test).length,
  }));

  ctx.log('sweeping features and neurons over the validation split…');
  let maxF = 0;
  for (let r0 = 0; r0 < valAct.rows; r0 += 4096) {
    const n = Math.min(4096, valAct.rows - r0);
    for (const v of sae.encode(valAct.data.subarray(r0 * dFF, (r0 + n) * dFF), n))
      maxF = Math.max(maxF, v);
  }
  const featureSweep = sweep(model, val, {
    layers: [layer],
    topK: config.topK,
    minContext: config.minContext,
    range: [0, Math.ceil(maxF)],
    features: { width: m, encode: (a, rows) => sae.encode(a, rows) },
  });
  const neuronSweep = sweep(model, val, {
    layers: [layer],
    topK: config.topK,
    minContext: config.minContext,
  });

  // Single neurons against features: how concentrated on one token is what they fire on?
  const featurePurity = Array.from({ length: m }, (_, j) =>
    purity(featureSweep, layer, j, val),
  ).filter((v): v is number => v !== null);
  const neuronPurity = Array.from({ length: dFF }, (_, n) =>
    purity(neuronSweep, layer, n, val),
  ).filter((v): v is number => v !== null);

  // Decoder direction of each feature: the neurons it writes to most.
  const decoderTop = Array.from({ length: m }, (_, j) => {
    const row = Array.from(sae.wDec.data.subarray(j * dFF, (j + 1) * dFF));
    return [...row.keys()]
      .sort((a, b) => Math.abs(row[b] as number) - Math.abs(row[a] as number) || a - b)
      .slice(0, 5)
      .map((n) => [n, r(row[n] as number, 3)]);
  });

  const show = (ids: number[]) => tokenizer.decode(ids);
  const describe = (s: NeuronSweep, unit: number) => {
    const i = neuronIndex(s, layer, unit);
    return {
      unit,
      max: r(s.max[i] as number, 3),
      frequency: r(s.fracPositive[i] as number, 4),
      purity: purity(s, layer, unit, val),
      topTokens: rankTokens(s, layer, unit, { k: 5 }).top.map((t) => ({
        token: show([t.token]),
        mean: r(t.mean, 3),
      })),
      topContexts: Array.from({ length: 3 }, (_, j) => {
        const position = s.topPositions[i * s.topK + j] as number;
        if (position < 0) return null;
        const c = context(val, position, 12, 3);
        return {
          value: r(s.topValues[i * s.topK + j] as number, 3),
          before: show(c.ids.slice(0, c.at)),
          token: show([c.ids[c.at] as number]),
          after: show(c.ids.slice(c.at + 1)),
        };
      }).filter((c) => c !== null),
    };
  };
  const rng = new Rng(`${config.seed}-examples`);
  const pick = (count: number, ok: (u: number) => boolean) => {
    const candidates = Array.from({ length: count }, (_, u) => u).filter(ok);
    const out: number[] = [];
    while (out.length < config.examples && candidates.length > 0)
      out.push(candidates.splice(rng.int(candidates.length), 1)[0] as number);
    return out.sort((a, b) => a - b);
  };
  const alive = (s: NeuronSweep) => (u: number) =>
    (s.fracPositive[neuronIndex(s, layer, u)] as number) > 0;
  const examples = {
    features: pick(m, alive(featureSweep)).map((j) => ({
      ...describe(featureSweep, j),
      decoderTop: decoderTop[j],
    })),
    neurons: pick(dFF, alive(neuronSweep)).map((n) => describe(neuronSweep, n)),
  };

  const caseStudy = {
    neuron: describe(neuronSweep, config.caseNeuron),
    features: [...Array(m).keys()]
      .sort(
        (a, b) =>
          (sae.wDec.data[b * dFF + config.caseNeuron] as number) -
            (sae.wDec.data[a * dFF + config.caseNeuron] as number) || a - b,
      )
      .slice(0, 4)
      .map((j) => ({
        ...describe(featureSweep, j),
        weight: r(sae.wDec.data[j * dFF + config.caseNeuron] as number, 3),
      })),
  };

  const site = `blocks.${layer}.mlp.hook_post`;
  const source = {
    kind: 'sae-features',
    site,
    checkpoint: ckpt.ref.path,
    modelSha256: ckpt.ref.modelSha256,
    data: { dir: ds.ref.dir, manifestHash: ds.data.manifestHash, split: 'val' },
    decoderTop,
  };
  const store = encodeSweep(featureSweep, { source });
  const results = {
    seconds: seconds(),
    trainSeconds,
    site,
    neurons: dFF,
    features: m,
    trainRows: trainAct.rows,
    steps: log.at(-1)?.steps ?? 0,
    inputScale: sae.inputScale,
    training: log.map((e) => ({
      step: e.step,
      mse: r(e.mse),
      l1: r(e.l1),
      l0: r(e.l0, 2),
      fve: r(e.fve),
    })),
    evaluation: {
      rows: ev.rows,
      mse: ev.mse,
      fve: ev.fve,
      l0: ev.l0,
      dead: ev.dead,
      deadFraction: ev.dead / m,
      dense: ev.dense,
      frequency,
    },
    loss,
    purity: { features: summarize(featurePurity), neurons: summarize(neuronPurity) },
    examples,
    caseStudy,
  };
  return {
    results,
    files: {
      'sae.safetensors': sae.toSafetensors({ site, checkpoint: ckpt.ref.path }),
      'features.safetensors': store['neurons.safetensors'],
      'features.json': store['neurons.json'],
    },
  };
}

type Results = Awaited<ReturnType<typeof compute>>['results'];

async function run(ctx: ExperimentContext, config: Config) {
  const out = await compute(ctx, config);
  return { ...out, report: () => report(config, out.results) };
}

function report(config: Config, res: Results): string {
  const pct = (v: number, d = 1) => `${(100 * v).toFixed(d)}%`;
  const e = res.evaluation;
  const L = res.loss;
  const quote = (s: string) => JSON.stringify(s).slice(1, -1).replace(/\|/g, '\\|');
  const unitLines = (
    u: Results['examples']['neurons'][number] & { decoderTop?: unknown },
    label: string,
  ) => {
    const lines = [
      `**${label}** · fires on ${pct(u.frequency, 2)} of tokens · max ${u.max} · purity ${u.purity ?? '–'}`,
      `top tokens: ${u.topTokens.map((t) => `\`${quote(t.token)}\` ${t.mean}`).join(', ')}`,
    ];
    if (Array.isArray(u.decoderTop))
      lines.push(
        `writes mostly to neurons ${(u.decoderTop as [number, number][]).map(([n, w]) => `N${n} (${w})`).join(', ')}`,
      );
    for (const c of u.topContexts)
      lines.push(`- ${c.value}: \`…${quote(c.before)}[${quote(c.token)}]${quote(c.after)}…\``);
    return lines.join('  \n');
  };
  const p = res.purity;
  return [
    `# Sparse autoencoder on ${res.site}`,
    '',
    `${res.features} features (${config.expansion}× the ${res.neurons} neurons), trained on ${res.trainRows.toLocaleString('en')} training-split tokens for ${config.epochs} epochs (${res.steps} steps of ${config.batchSize}, λ = ${config.l1}, lr ${config.lr}). Evaluated on all ${e.rows.toLocaleString('en')} validation tokens.`,
    '',
    '## Reconstruction and sparsity',
    '',
    '| | |',
    '|---|---|',
    `| variance explained | ${pct(e.fve)} |`,
    `| active features per token (L0) | ${e.l0.toFixed(1)} of ${res.features} |`,
    `| dead features (never active on validation) | ${e.dead} (${pct(e.deadFraction)}) |`,
    `| dense features (active on > 10% of tokens) | ${e.dense} |`,
    '',
    `Firing frequency: ${e.frequency.map((f) => `${f.band}: ${f.features}`).join(' · ')}.`,
    '',
    '## Loss recovered',
    '',
    `Next-token loss on validation text with the layer's MLP activations replaced:`,
    '',
    '| activations | loss |',
    '|---|---|',
    `| original | ${L.clean.toFixed(4)} |`,
    `| SAE reconstruction | ${L.sae.toFixed(4)} |`,
    `| mean (every token the same) | ${L.meanAblated.toFixed(4)} |`,
    `| zero | ${L.zeroAblated.toFixed(4)} |`,
    '',
    `Loss recovered: **${pct(L.recoveredVsMean)}** against mean ablation, ${pct(L.recoveredVsZero)} against zero ablation.`,
    '',
    '## Features against single neurons',
    '',
    `Token purity: the share of a unit's top ${config.topK} activations on validation text that fall on the single most common token among them (units active on fewer than ${config.topK} tokens left out).`,
    '',
    '| | units | mean | median | ≥ 90% one token | ≤ 50% one token |',
    '|---|---|---|---|---|---|',
    `| neurons | ${p.neurons.units} | ${p.neurons.mean} | ${p.neurons.median} | ${pct(p.neurons.atLeast90)} | ${pct(p.neurons.atMost50)} |`,
    `| SAE features | ${p.features.units} | ${p.features.mean} | ${p.features.median} | ${pct(p.features.atLeast90)} | ${pct(p.features.atMost50)} |`,
    '',
    `Purity is a crude proxy: a feature that tracks one token is easy to read but not the only kind of interpretable feature, and a context feature (e.g. "inside a speaker name") can be clear yet span many tokens.`,
    '',
    `## Case study: neuron L${config.layer}N${config.caseNeuron} and the features that write to it`,
    '',
    unitLines(res.caseStudy.neuron, `L${config.layer}N${config.caseNeuron}`),
    '',
    `The features whose decoder direction has the largest entry for this neuron:`,
    '',
    ...res.caseStudy.features.map(
      (u) => `${unitLines(u, `F${u.unit}`)}  \n(weight on N${config.caseNeuron}: ${u.weight})\n`,
    ),
    `## Randomly chosen examples (seed "${config.seed}-examples")`,
    '',
    '### Features',
    '',
    ...res.examples.features.map((u) => `${unitLines(u, `F${u.unit}`)}\n`),
    '### Neurons',
    '',
    ...res.examples.neurons.map((u) => `${unitLines(u, `L${config.layer}N${u.unit}`)}\n`),
    '## Observations',
    '',
    '(To be written after reading the tables.)',
    '',
  ].join('\n');
}

export const sae: Runner<Config> = {
  name: 'sae',
  description: 'Sparse autoencoder on an MLP layer: features vs neurons (spec §9.7)',
  needs: { checkpoint: true, dataset: 'prepared' },
  defaultCheckpoint: 'checkpoints/shakespeare-baseline/step-002250',
  defaults,
  volatile: ['seconds', 'trainSeconds'],
  compareFiles: ['sae.safetensors', 'features.safetensors', 'features.json'],
  run,
};
