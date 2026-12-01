/**
 * Semantic similarity across layers (issue 801, spec §9.4). Every pair is
 * reported against a baseline of random pairs of frequent words at the same
 * layer, raw and after mean-centring; probe words split into several
 * tokens, or rare in the training data, are flagged.
 */
import {
  cosine,
  layerSweep,
  nearestNeighbours,
  sentenceRepresentations,
  sweepSites,
  tokenEmbedding,
  wordTokens,
} from '../../interp/similarity';
import type { ExperimentContext, Runner } from './framework';

const defaults = {
  related: [
    ['king', 'queen'],
    ['dog', 'cat'],
    ['happy', 'joyful'],
    ['car', 'automobile'],
    ['lord', 'lady'],
    ['father', 'mother'],
    ['day', 'night'],
    ['sword', 'dagger'],
  ] as [string, string][],
  controls: [
    ['king', 'cat'],
    ['dog', 'joyful'],
    ['happy', 'automobile'],
    ['queen', 'sword'],
    ['father', 'night'],
  ] as [string, string][],
  contexts: [
    'I saw the {w} today.',
    'O, the {w}!',
    'And there the {w} stood,',
    'What is the {w}?',
    'Speak not of the {w}.',
  ],
  sentences: [
    ['The king is dead.', 'The queen is dead.', 'a word swapped for a related one'],
    ['The king is dead.', 'Long live the king!', 'same topic, different words'],
    ['The king is dead.', 'Give me some wine.', 'unrelated'],
    ['I love thee well.', 'I hate thee well.', 'one word swapped for its opposite'],
  ] as [string, string, string][],
  randomPairs: 400,
  /** Baseline vocabulary: this many most frequent single-token lower-case words. */
  baselineWordCount: 150,
  seed: 'similarity',
};
type Config = typeof defaults;

const fmt = (n: number, d = 3) => (Number.isFinite(n) ? n.toFixed(d) : '–');
const table = (head: string[], rows: string[][]) =>
  [
    `| ${head.join(' | ')} |`,
    `|${head.map(() => '---').join('|')}|`,
    ...rows.map((r) => `| ${r.join(' | ')} |`),
  ].join('\n');

async function run(ctx: ExperimentContext, config: Config) {
  const { model } = ctx.checkpoint as NonNullable<ExperimentContext['checkpoint']>;
  const dataset = (ctx.dataset as NonNullable<ExperimentContext['dataset']>).data;
  const { tokenizer } = dataset;
  const t0 = performance.now();

  // How often does a word (as " word") occur in the training split?
  const occurrences = (ids: number[]) => {
    let n = 0;
    const t = dataset.train;
    outer: for (let i = 0; i + ids.length <= t.length; i++) {
      for (let j = 0; j < ids.length; j++) if (t[i + j] !== ids[j]) continue outer;
      n++;
    }
    return n;
  };
  const probeWords = new Set([...config.related, ...config.controls].flat());
  const counts = new Map<number, number>();
  for (const id of dataset.train) counts.set(id, (counts.get(id) ?? 0) + 1);
  const baselineWords = [...counts.entries()]
    .map(([id, n]) => ({ text: tokenizer.decode([id]), n }))
    .filter(({ text }) => /^ [a-z]{3,}$/.test(text) && !probeWords.has(text.slice(1)))
    .sort((a, b) => b.n - a.n)
    .slice(0, config.baselineWordCount)
    .map(({ text }) => text.slice(1));

  ctx.log(`sweeping ${probeWords.size} probe words and ${baselineWords.length} baseline words…`);
  const sweep = layerSweep(model, tokenizer, {
    related: config.related,
    controls: config.controls,
    baselineWords,
    contexts: config.contexts,
    randomPairs: config.randomPairs,
    seed: config.seed,
  });
  const sites = sweepSites(model);
  const probes = [...probeWords].map((w) => {
    const t = wordTokens(tokenizer, w);
    return { word: w, tokens: t.strings, multiToken: t.multiToken, trainCount: occurrences(t.ids) };
  });
  const neighbours = probes
    .filter((p) => !p.multiToken)
    .map((p) => ({
      word: p.word,
      neighbours: nearestNeighbours(model, wordTokens(tokenizer, p.word).ids[0] as number, 8).map(
        (n) => ({
          token: tokenizer.decode([n.id]),
          cosine: Number(n.cosine.toFixed(3)),
        }),
      ),
    }));
  const staticPairs = [...config.related, ...config.controls].map(([a, b]) => ({
    a,
    b,
    cosine: cosine(
      tokenEmbedding(model, wordTokens(tokenizer, a)),
      tokenEmbedding(model, wordTokens(tokenizer, b)),
    ),
  }));
  const sentences = config.sentences.map(([a, b, note]) => {
    const ra = sentenceRepresentations(model, tokenizer, a, sites);
    const rb = sentenceRepresentations(model, tokenizer, b, sites);
    return {
      a,
      b,
      note,
      cosine: sites.map((_, s) => cosine(ra[s] as Float64Array, rb[s] as Float64Array)),
    };
  });
  const results = {
    seconds: Number(((performance.now() - t0) / 1000).toFixed(1)),
    sites,
    probes,
    sweep: { ...sweep, words: undefined },
    staticPairs,
    neighbours,
    sentences,
  };

  const siteLabel = (s: string) =>
    s === 'hook_embed' ? 'embedding' : `after block ${s.split('.')[1]}`;
  const report = (manifest: {
    runId: string;
    command: string;
    checkpoint?: { path: string };
  }) => `# Semantic similarity across layers (issue 801)

Checkpoint \`${manifest.checkpoint?.path}\`, record \`${manifest.runId}\`. Generated by \`${manifest.command}\` (${results.seconds} s).

**Method.**
- **Representations:** each word's representation at a layer is the residual stream at the word, averaged over ${config.contexts.length} context sentences (${config.contexts.map((c) => `"${c}"`).join(', ')}). "Embedding" is the input to block 0, \`hook_embed\`, which is the word's \`wte\` row in every context.
- **Baseline:** cosines of ${results.sweep.baseline[0]?.n} random pairs of the ${baselineWords.length} most frequent single-token words in the training split, at the same layer. **z** is the number of baseline standard deviations above the baseline mean; **pct** is the share of random pairs scoring lower.
- **Centred cosines** subtract the mean representation over all words at that layer.

## Probe words

${table(
  ['word', 'tokens', 'occurrences in training text'],
  probes.map((p) => [
    p.word,
    p.tokens.map((t) => `\`${JSON.stringify(t).slice(1, -1)}\``).join(' '),
    `${p.trainCount}${p.multiToken ? ' · **split into several tokens**' : ''}${p.trainCount < 5 ? ' · **rare or unseen**' : ''}`,
  ]),
)}

## Random-pair baseline per layer

${table(
  ['layer', 'mean', 'sd', '5%', '50%', '95%', 'centred mean', 'centred sd'],
  sites.map((s, i) => {
    const b = results.sweep.baseline[i] as {
      mean: number;
      sd: number;
      p05: number;
      p50: number;
      p95: number;
    };
    const c = results.sweep.centeredBaseline[i] as { mean: number; sd: number };
    return [
      siteLabel(s),
      fmt(b.mean),
      fmt(b.sd),
      fmt(b.p05),
      fmt(b.p50),
      fmt(b.p95),
      fmt(c.mean),
      fmt(c.sd),
    ];
  }),
)}

## Pairs per layer: raw cosine (z, pct)

${table(
  ['pair', 'kind', ...sites.map(siteLabel)],
  results.sweep.pairs.map((p) => [
    `${p.a} / ${p.b}`,
    p.kind,
    ...p.raw.map(
      (r, i) =>
        `${fmt(r)} (${fmt(p.z[i] as number, 1)}, ${Math.round(100 * (p.percentile[i] as number))}%)`,
    ),
  ]),
)}

## Pairs per layer: centred cosine

${table(
  ['pair', 'kind', ...sites.map(siteLabel)],
  results.sweep.pairs.map((p) => [`${p.a} / ${p.b}`, p.kind, ...p.centered.map((c) => fmt(c))]),
)}

## Static token embeddings

${table(
  ['pair', 'cosine of wte rows'],
  staticPairs.map((p) => [`${p.a} / ${p.b}`, fmt(p.cosine)]),
)}

Nearest neighbours by embedding cosine (single-token probes):

${neighbours.map((n) => `- **${n.word}**: ${n.neighbours.map((x) => `\`${JSON.stringify(x.token).slice(1, -1)}\` ${x.cosine}`).join(', ')}`).join('\n')}

## Mean-pooled sentences

${table(
  ['sentence A', 'sentence B', 'relation', ...sites.map(siteLabel)],
  sentences.map((s) => [s.a, s.b, s.note, ...s.cosine.map((c) => fmt(c))]),
)}

## Observations

(To be written after reading the tables.)
`;
  return { results, report };
}

export const similarity: Runner<Config> = {
  name: 'similarity',
  description:
    'Word and sentence similarity across layers against a random-pair baseline (spec §9.4)',
  needs: { checkpoint: true, dataset: 'prepared' },
  defaultCheckpoint: 'checkpoints/shakespeare-baseline/step-002250',
  defaults,
  volatile: ['seconds'],
  run,
  fromLegacy: (legacy) => {
    const c = legacy.config as Record<string, unknown>;
    return {
      config: {
        related: c.related as Config['related'],
        controls: c.controls as Config['controls'],
        contexts: c.contexts as string[],
        sentences: c.sentences as Config['sentences'],
        randomPairs: c.randomPairs as number,
        baselineWordCount: (c.baselineWords as string[]).length,
        seed: (c.seed as string) ?? 'similarity',
      },
      checkpoint: legacy.checkpoint as string,
    };
  },
};
