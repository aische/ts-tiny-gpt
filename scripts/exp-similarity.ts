/**
 * Experiment (issue 801, spec §9.4): do related words get similar
 * representations, and how does that change through the layers?
 *
 *   pnpm exp:similarity [--ckpt checkpoints/shakespeare-baseline/step-002250] [--pairs 400]
 *
 * Writes experiments/similarity/<run-id>/ {manifest.json, results.json, report.md}.
 * Every pair is reported against a baseline of random pairs of frequent words
 * at the same layer, raw and after mean-centring; probe words split into
 * several tokens, or rare in the training data, are flagged.
 */
import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import {
  cosine,
  layerSweep,
  nearestNeighbours,
  sentenceRepresentations,
  sweepSites,
  tokenEmbedding,
  wordTokens,
} from '../src/interp/similarity';
import { modelFromCheckpoint } from '../src/io/checkpoint';
import { loadCheckpoint } from '../src/node/fs-checkpoint';
import { loadDataset, sha256 } from '../src/node/fs-dataset';
import { writeFileAtomic } from '../src/node/fs-io';

const ROOT = join(import.meta.dirname, '..');
const { values } = parseArgs({
  options: {
    ckpt: { type: 'string', default: 'checkpoints/shakespeare-baseline/step-002250' },
    data: { type: 'string' },
    pairs: { type: 'string', default: '400' },
    'baseline-words': { type: 'string', default: '150' },
  },
});

const RELATED: [string, string][] = [
  ['king', 'queen'],
  ['dog', 'cat'],
  ['happy', 'joyful'],
  ['car', 'automobile'],
  ['lord', 'lady'],
  ['father', 'mother'],
  ['day', 'night'],
  ['sword', 'dagger'],
];
const CONTROLS: [string, string][] = [
  ['king', 'cat'],
  ['dog', 'joyful'],
  ['happy', 'automobile'],
  ['queen', 'sword'],
  ['father', 'night'],
];
const CONTEXTS = [
  'I saw the {w} today.',
  'O, the {w}!',
  'And there the {w} stood,',
  'What is the {w}?',
  'Speak not of the {w}.',
];
const SENTENCES: [string, string, string][] = [
  ['The king is dead.', 'The queen is dead.', 'a word swapped for a related one'],
  ['The king is dead.', 'Long live the king!', 'same topic, different words'],
  ['The king is dead.', 'Give me some wine.', 'unrelated'],
  ['I love thee well.', 'I hate thee well.', 'one word swapped for its opposite'],
];

const ckpt = await loadCheckpoint(resolve(values.ckpt), { optimizer: false });
const model = modelFromCheckpoint(ckpt);
const dataDir = resolve(values.data ?? join(ROOT, ckpt.meta.data?.dir ?? ''));
const dataset = await loadDataset(dataDir);
const { tokenizer } = dataset;
const fmt = (n: number, d = 3) => (Number.isFinite(n) ? n.toFixed(d) : '–');

// How often does a word (as " word") occur in the training split?
function occurrences(ids: number[]): number {
  let n = 0;
  const t = dataset.train;
  outer: for (let i = 0; i + ids.length <= t.length; i++) {
    for (let j = 0; j < ids.length; j++) if (t[i + j] !== ids[j]) continue outer;
    n++;
  }
  return n;
}

// Baseline vocabulary: the most frequent single-token lower-case words (" word"), excluding the probes.
const probeWords = new Set([...RELATED, ...CONTROLS].flat());
const counts = new Map<number, number>();
for (const id of dataset.train) counts.set(id, (counts.get(id) ?? 0) + 1);
const baselineWords = [...counts.entries()]
  .map(([id, n]) => ({ text: tokenizer.decode([id]), n }))
  .filter(({ text }) => /^ [a-z]{3,}$/.test(text) && !probeWords.has(text.slice(1)))
  .sort((a, b) => b.n - a.n)
  .slice(0, Number(values['baseline-words']))
  .map(({ text }) => text.slice(1));

console.log(
  `Sweeping ${probeWords.size} probe words and ${baselineWords.length} baseline words through ${relative(ROOT, ckpt.dir)}…`,
);
const t0 = performance.now();
const sweep = layerSweep(model, tokenizer, {
  related: RELATED,
  controls: CONTROLS,
  baselineWords,
  contexts: CONTEXTS,
  randomPairs: Number(values.pairs),
});
const sites = sweepSites(model);
const siteLabel = (s: string) =>
  s === 'hook_embed' ? 'embedding' : `after block ${s.split('.')[1]}`;

const probes = [...probeWords].map((w) => {
  const t = wordTokens(tokenizer, w);
  return { word: w, tokens: t.strings, multiToken: t.multiToken, trainCount: occurrences(t.ids) };
});
const neighbours = probes
  .filter((p) => !p.multiToken)
  .map((p) => {
    const t = wordTokens(tokenizer, p.word);
    return {
      word: p.word,
      neighbours: nearestNeighbours(model, t.ids[0] as number, 8).map((n) => ({
        token: tokenizer.decode([n.id]),
        cosine: Number(n.cosine.toFixed(3)),
      })),
    };
  });
const staticPairs = [...RELATED, ...CONTROLS].map(([a, b]) => ({
  a,
  b,
  cosine: cosine(
    tokenEmbedding(model, wordTokens(tokenizer, a)),
    tokenEmbedding(model, wordTokens(tokenizer, b)),
  ),
}));
const sentences = SENTENCES.map(([a, b, note]) => {
  const ra = sentenceRepresentations(model, tokenizer, a, sites);
  const rb = sentenceRepresentations(model, tokenizer, b, sites);
  return {
    a,
    b,
    note,
    cosine: sites.map((_, s) => cosine(ra[s] as Float64Array, rb[s] as Float64Array)),
  };
});
const seconds = (performance.now() - t0) / 1000;

// --- Record ---
const runId = new Date().toISOString().replace(/:/g, '-').replace(/\..*$/, '');
const outDir = join(ROOT, 'experiments', 'similarity', runId);
const git = (...args: string[]) => {
  try {
    return execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
};
const manifest = {
  experiment: 'similarity',
  runId,
  createdAt: new Date().toISOString(),
  git: {
    sha: git('rev-parse', 'HEAD'),
    dirty: (git('status', '--porcelain', '--untracked-files=no') ?? '') !== '',
  },
  command: `pnpm exp:similarity ${process.argv.slice(2).join(' ')}`.trim(),
  checkpoint: relative(ROOT, ckpt.dir),
  modelSha256: sha256(await readFile(join(ckpt.dir, 'model.safetensors'))),
  data: { dir: relative(ROOT, dataDir), manifestHash: dataset.manifestHash },
  config: {
    related: RELATED,
    controls: CONTROLS,
    contexts: CONTEXTS,
    randomPairs: Number(values.pairs),
    baselineWords,
    sentences: SENTENCES,
    seed: 'similarity',
  },
};
const results = {
  seconds: Number(seconds.toFixed(1)),
  sites,
  probes,
  sweep: { ...sweep, words: undefined },
  staticPairs,
  neighbours,
  sentences,
};

const table = (head: string[], rows: string[][]) =>
  [
    `| ${head.join(' | ')} |`,
    `|${head.map(() => '---').join('|')}|`,
    ...rows.map((r) => `| ${r.join(' | ')} |`),
  ].join('\n');
const report = `# Semantic similarity across layers (issue 801)

Checkpoint \`${manifest.checkpoint}\`, record \`${runId}\`. Generated by \`${manifest.command}\` (${results.seconds} s).

**Method.**
- **Representations:** each word's representation at a layer is the residual stream at the word, averaged over ${CONTEXTS.length} context sentences (${CONTEXTS.map((c) => `"${c}"`).join(', ')}). "Embedding" is the input to block 0, \`hook_embed\`, which is the word's \`wte\` row in every context.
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

(Written after reading the tables; see the issue.)
`;
const json = (v: unknown) => `${JSON.stringify(v, null, 2)}\n`;
await writeFileAtomic(join(outDir, 'manifest.json'), json(manifest));
await writeFileAtomic(join(outDir, 'results.json'), json(results));
await writeFileAtomic(join(outDir, 'report.md'), report);
console.log(`Done in ${results.seconds} s → ${relative(ROOT, outDir)}/`);
