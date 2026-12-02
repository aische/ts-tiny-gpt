/**
 * Which heads and neurons matter, judged by switching them off (issue 802,
 * spec §9.5): every head (zero and mean), every neuron of chosen layers
 * (mean), a case study of one neuron against random ones, and generations
 * with and without the most important components.
 */
import {
  ablateHeads,
  ablateNeurons,
  compareNextToken,
  generationDiff,
  type HookSpec,
  lossDiff,
  rankAblations,
  siteMeans,
} from '../../interp/ablation';
import { Rng } from '../../util/rng';
import type { ExperimentContext, Runner } from './framework';

interface CaseStudy {
  layer: number;
  neuron: number;
  names: string[];
  lead: string;
  randomNeurons: number;
  seed: string;
}

const defaults = {
  /** Layers whose neurons are ranked one by one. */
  layers: [0, 3],
  /** The Shakespeare speaker-name neuron (705); null skips the case study (other corpora, 903). */
  caseStudy: {
    layer: 3,
    neuron: 264,
    names: ['TRANIO', 'GREMIO', 'LUCENTIO', 'HORTENSIO', 'BAPTISTA', 'BIONDELLO'],
    lead: 'I pray you, sir, what is the matter?\n\n',
    randomNeurons: 20,
    seed: 'random-neurons',
  } as CaseStudy | null,
  generation: { prompt: 'TRANIO:\n', maxNewTokens: 80, temperature: 0.8, topK: 40, seed: 7 },
};
type Config = typeof defaults;

const fmt = (v: number, d = 4) => (v >= 0 ? '+' : '') + v.toFixed(d);
const table = (head: string[], rows: string[][]) =>
  [
    `| ${head.join(' | ')} |`,
    `|${head.map(() => '---').join('|')}|`,
    ...rows.map((r) => `| ${r.join(' | ')} |`),
  ].join('\n');
const quantiles = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  const q = (f: number) => s[Math.min(s.length - 1, Math.floor(f * s.length))] as number;
  return { min: s[0] as number, p50: q(0.5), p90: q(0.9), p99: q(0.99), max: s.at(-1) as number };
};

async function run(ctx: ExperimentContext, config: Config) {
  const { model } = ctx.checkpoint as NonNullable<ExperimentContext['checkpoint']>;
  const dataset = (ctx.dataset as NonNullable<ExperimentContext['dataset']>).data;
  const { tokenizer } = dataset;
  const { nLayer, nHead, dFF } = model.config;
  const val = dataset.val;
  const t0 = performance.now();
  const cs = config.caseStudy;

  // Mean activations (for mean ablation) from a different part of the validation split than the loss.
  const meanTokens = val.subarray(val.length / 2);
  const lossTokens = val.subarray(0, val.length / 2);
  const LOSS = { batchSize: 8, maxBatches: 2 }; // 2,048 tokens
  const NEURON_LOSS = { batchSize: 8, maxBatches: 1 }; // 1,024 tokens per neuron
  ctx.log('mean activations…');
  const neuronMeans = Array.from({ length: nLayer }, (_, l) =>
    siteMeans(model, meanTokens, `blocks.${l}.mlp.hook_post`),
  );
  const headMeans = Array.from({ length: nLayer }, (_, l) =>
    siteMeans(model, meanTokens, `blocks.${l}.attn.hook_z`),
  );
  const nm = (l: number) => neuronMeans[l] as Float64Array;
  const hm = (l: number) => headMeans[l] as Float64Array;
  const base = lossDiff(model, lossTokens, [], LOSS).base;

  ctx.log('heads…');
  const heads = Array.from({ length: nLayer }, (_, l) =>
    Array.from({ length: nHead }, (_, h) => ({
      layer: l,
      head: h,
      zero: lossDiff(model, lossTokens, [ablateHeads(l, [h])], LOSS).diff,
      mean: lossDiff(model, lossTokens, [ablateHeads(l, [h], 'mean', { means: hm(l) })], LOSS).diff,
    })),
  ).flat();
  const allHeads = Array.from({ length: nLayer }, (_, l) => ({
    layer: l,
    mean: lossDiff(
      model,
      lossTokens,
      [ablateHeads(l, [...Array(nHead).keys()], 'mean', { means: hm(l) })],
      LOSS,
    ).diff,
  }));

  const neurons: Record<number, { label: string; lossIncrease: number }[]> = {};
  for (const l of config.layers) {
    ctx.log(`neurons of layer ${l}…`);
    neurons[l] = rankAblations(
      model,
      lossTokens,
      Array.from({ length: dFF }, (_, n) => ({
        label: `L${l}N${n}`,
        hooks: [ablateNeurons(l, [n], 'mean', { means: nm(l) })],
      })),
      NEURON_LOSS,
    );
  }

  const caseStudy = (cs: CaseStudy) => {
    ctx.log('case study…');
    const colon = (hooks: HookSpec[]) =>
      cs.names.map(
        (name) =>
          compareNextToken(model, tokenizer, `${cs.lead}${name}`, hooks, { targets: [':'] })
            .targets[0]?.ablated as number,
      );
    const colonBase = colon([]);
    const colonNeuron = colon([
      ablateNeurons(cs.layer, [cs.neuron], 'mean', { means: nm(cs.layer) }),
    ]);
    const rng = new Rng(cs.seed);
    const randomNeurons = Array.from({ length: cs.randomNeurons }, () => rng.int(dFF)).filter(
      (n) => n !== cs.neuron,
    );
    const colonRandom = randomNeurons.map((n) => {
      const p = colon([ablateNeurons(cs.layer, [n], 'mean', { means: nm(cs.layer) })]);
      return {
        neuron: n,
        meanDrop: colonBase.reduce((s, b, i) => s + b - (p[i] as number), 0) / p.length,
      };
    });
    const dropNeuron =
      colonBase.reduce((s, b, i) => s + b - (colonNeuron[i] as number), 0) / colonBase.length;
    const lossNeuron = lossDiff(
      model,
      lossTokens,
      [ablateNeurons(cs.layer, [cs.neuron], 'mean', { means: nm(cs.layer) })],
      LOSS,
    ).diff;
    return { colonBase, colonNeuron, randomNeurons, colonRandom, dropNeuron, lossNeuron };
  };
  const caseResult = cs ? caseStudy(cs) : null;

  ctx.log('generations…');
  const topHead = [...heads].sort((a, b) => b.mean - a.mean)[0] as { layer: number; head: number };
  // The most important neuron of the first swept layer (the case-study neuron is covered separately).
  const topNeuron = neurons[config.layers[0] as number]?.[0]?.label ?? `L${config.layers[0]}N0`;
  const [topL, topN] = topNeuron.slice(1).split('N').map(Number) as [number, number];
  const { prompt, ...genOptions } = config.generation;
  const caseLabel = cs ? `L${cs.layer}N${cs.neuron}` : '';
  const generations = [
    {
      what: `head L${topHead.layer}H${topHead.head} (mean)`,
      hooks: [ablateHeads(topHead.layer, [topHead.head], 'mean', { means: hm(topHead.layer) })],
    },
    {
      what: `all heads of layer 0 (mean)`,
      hooks: [ablateHeads(0, [...Array(nHead).keys()], 'mean', { means: hm(0) })],
    },
    {
      what: `neuron ${topNeuron} (mean)`,
      hooks: [ablateNeurons(topL, [topN], 'mean', { means: nm(topL) })],
    },
    ...(cs
      ? [
          {
            what: `neuron ${caseLabel} (mean)`,
            hooks: [ablateNeurons(cs.layer, [cs.neuron], 'mean', { means: nm(cs.layer) })],
          },
        ]
      : []),
  ].map((g) => ({
    what: g.what,
    ...generationDiff(model, tokenizer, prompt, g.hooks, genOptions),
  }));

  const results = {
    seconds: Number(((performance.now() - t0) / 1000).toFixed(1)),
    baseLoss: base,
    heads,
    allHeads,
    neurons: Object.fromEntries(
      Object.entries(neurons).map(([l, r]) => [
        l,
        { top: r.slice(0, 15), bottom: r.slice(-5), all: r },
      ]),
    ),
    caseStudy: caseResult && {
      colonBase: caseResult.colonBase,
      colon264: caseResult.colonNeuron,
      drop264: caseResult.dropNeuron,
      randomDrops: caseResult.colonRandom,
      loss264: caseResult.lossNeuron,
    },
    generations,
  };

  const report = (manifest: {
    runId: string;
    command: string;
    checkpoint?: { path: string };
  }) => `# Ablation: which components matter? (issue 802)

Checkpoint \`${manifest.checkpoint?.path}\`, record \`${manifest.runId}\`. Generated by \`${manifest.command}\` (${results.seconds} s).

**Method.**
- **Loss:** mean next-token loss on 2,048 validation tokens (1,024 for the per-neuron sweep). The baseline loss is **${base.toFixed(4)}**.
- **Mean ablation:** replaces a component with its mean activation measured on a *different* part of the validation split. Zero ablation sets it to 0.
- **Heads** are ablated at \`hook_z\`, before the output projection.
- **Reading the numbers:** a positive loss increase means the model got worse without the component.

## Heads

${table(
  ['head', 'zero ablation', 'mean ablation'],
  heads.map((h) => [`L${h.layer}H${h.head}`, fmt(h.zero), fmt(h.mean)]),
)}

All heads of a layer at once (mean): ${allHeads.map((a) => `layer ${a.layer} ${fmt(a.mean)}`).join(' · ')}.

## Neurons (mean ablation, one at a time)

${config.layers
  .map((l) => {
    const r = neurons[l] as { label: string; lossIncrease: number }[];
    const qs = quantiles(r.map((x) => x.lossIncrease));
    return `### Layer ${l}

Loss increase over its ${dFF} neurons: min ${fmt(qs.min)}, median ${fmt(qs.p50)}, 90% ${fmt(qs.p90)}, 99% ${fmt(qs.p99)}, max ${fmt(qs.max)}.

Largest effects: ${r
      .slice(0, 10)
      .map((x) => `${x.label} ${fmt(x.lossIncrease)}`)
      .join(', ')}.

Ablation *helps* most: ${r
      .slice(-5)
      .reverse()
      .map((x) => `${x.label} ${fmt(x.lossIncrease)}`)
      .join(', ')}.`;
  })
  .join('\n\n')}

${
  cs && caseResult
    ? `## Case study: neuron ${caseLabel}

Does the neuron *cause* the prediction of ":" after a speaker name? Prompt "${JSON.stringify(cs.lead).slice(1, -1)}<NAME>"; probability of ":" next:

${table(
  ['name', 'intact', `${caseLabel} mean-ablated`],
  cs.names.map((n, i) => [
    n,
    (caseResult.colonBase[i] as number).toFixed(4),
    (caseResult.colonNeuron[i] as number).toFixed(4),
  ]),
)}

- **Mean drop for ${caseLabel}:** ${fmt(caseResult.dropNeuron)}.
- **Mean drop for ${caseResult.randomNeurons.length} random layer-${cs.layer} neurons:** median ${fmt(quantiles(caseResult.colonRandom.map((r) => r.meanDrop)).p50)}, max ${fmt(Math.max(...caseResult.colonRandom.map((r) => r.meanDrop)))}.
- **Validation loss** increase from ablating ${caseLabel}: ${fmt(caseResult.lossNeuron)}.

`
    : ''
}## Generation with and without ablation

Prompt "${JSON.stringify(prompt).slice(1, -1)}", ${genOptions.maxNewTokens} tokens, temperature ${genOptions.temperature}, top-k ${genOptions.topK}, seed ${genOptions.seed}.

${generations
  .map(
    (
      g,
    ) => `**${g.what}:** ${g.identical ? 'identical' : `same for the first ${g.sameTokens} of ${g.total} tokens`}.

\`\`\`text
intact:  ${JSON.stringify(g.base).slice(1, -1)}
ablated: ${JSON.stringify(g.ablated).slice(1, -1)}
\`\`\``,
  )
  .join('\n\n')}

## Observations

(To be written after reading the tables.)
`;
  return { results, report };
}

export const ablation: Runner<Config> = {
  name: 'ablation',
  description:
    'Switch heads and neurons off and measure the effect on loss, predictions and generated text (spec §9.5)',
  needs: { checkpoint: true, dataset: 'prepared' },
  defaultCheckpoint: 'checkpoints/shakespeare-baseline/step-002250',
  defaults,
  volatile: ['seconds'],
  run,
  fromLegacy: (legacy) => {
    const c = legacy.config as {
      layers: number[];
      caseStudy: { names: string[]; lead: string };
      generation: Config['generation'];
    };
    return {
      config: {
        layers: c.layers,
        caseStudy: {
          ...(defaults.caseStudy as CaseStudy),
          names: c.caseStudy.names,
          lead: c.caseStudy.lead,
        },
        generation: c.generation,
      },
      checkpoint: legacy.checkpoint as string,
    };
  },
};
