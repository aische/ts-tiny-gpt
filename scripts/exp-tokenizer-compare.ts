/**
 * Experiment (issue 105): how does vocabulary size change tokenization of Tiny Shakespeare?
 *
 *   pnpm exp:tokenizers
 *
 * Trains BPE tokenizers of several sizes on the training split, measures them
 * on the training split and on the held-out validation split, and writes
 * experiments/tokenizer-comparison/<run-id>/{manifest.json, results.json, report.md}.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { join, relative } from 'node:path';
import { writeFileAtomic } from '../src/node/fs-io';
import { trainBpe } from '../src/tokenizer/bpe-train';
import { GPT2_PATTERN } from '../src/tokenizer/pretokenize';
import { END_OF_TEXT, Tokenizer } from '../src/tokenizer/tokenizer';
import { splitTrainVal } from '../src/training/dataset';

const ROOT = join(import.meta.dirname, '..');
const EXPERIMENT = 'tokenizer-comparison';
const DATA_FILE = join(ROOT, 'data', 'raw', 'tinyshakespeare.txt');

const CONFIG = {
  vocabSizes: [2000, 4000, 8000],
  valFraction: 0.1,
  specialTokens: [END_OF_TEXT],
  minFrequency: 2,
  rareThreshold: 5,
  /** Spec §3.1 model, for parameter and compute estimates. */
  model: { dModel: 128, nLayer: 4, dFF: 512, nCtx: 128 },
  /** Batch shape for "steps per epoch" (D-11). */
  batch: { batchSize: 16, seqLen: 128 },
};

/** Probe words, with the leading space they have mid-sentence (see pretokenize.ts). */
const PROBES = [
  ' kingdom',
  ' understanding',
  ' Romeo',
  ' thou art',
  ' wherefore',
  ' Northumberland',
  ' unfathomable',
  ' smartphone',
  'ROMEO:\nWherefore art thou Romeo?',
];

/** Measurements for one vocabulary size. */
interface Row {
  vocabSize: number;
  merges: number;
  train: { tokens: number; bytesPerToken: number; stepsPerEpoch: number };
  val: { tokens: number; bytesPerToken: number };
  learnedTokens: { unused: number; rare: number; total: number };
  /** Share of validation tokens whose id occurs fewer than rareThreshold times in train. */
  valTokensRareInTrain: number;
  params: { embedding: number; total: number; embeddingShare: number };
  compute: { flopsPerToken: number; gflopPerEpoch: number };
  /** Probe text → its tokens, as readable strings. */
  probes: Record<string, string[]>;
}

interface ReportInfo {
  runId: string;
  git: { sha: string; dirty: boolean };
  dataset: {
    file: string;
    bytes: number;
    split: { valFraction: number; trainBytes: number; valBytes: number };
  };
}

/** Parameter count of the spec model with vocabulary V (D-10 breakdown). */
function paramCount(V: number) {
  const { dModel: d, nLayer: L, dFF: ff, nCtx } = CONFIG.model;
  const perBlock = 4 * d + (3 * d * d + 3 * d) + (d * d + d) + (d * ff + ff) + (ff * d + d);
  const embedding = V * d;
  return { embedding, total: embedding + nCtx * d + L * perBlock + 2 * d };
}

/**
 * Training FLOPs per token, forward + backward ≈ 3× forward (D-11 estimate):
 * block matmuls 2·weights, tied LM head 2·d·V, attention 4·T·d per layer.
 */
function flopsPerToken(V: number) {
  const { dModel: d, nLayer: L, dFF: ff } = CONFIG.model;
  const T = CONFIG.batch.seqLen;
  const blockWeights = L * (4 * d * d + 2 * d * ff);
  return 3 * (2 * blockWeights + 2 * d * V + 4 * L * T * d);
}

const visible = (s: string) => s.replace(/ /g, '␣').replace(/\n/g, '↵');
const fmt = (n: number) => n.toLocaleString('en');
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

function git(...args: string[]): string {
  try {
    return execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch {
    return '';
  }
}

async function main() {
  const bytes = await readFile(DATA_FILE).catch(() => {
    throw new Error(`${relative(ROOT, DATA_FILE)} not found; run pnpm data:fetch first`);
  });
  const text = new TextDecoder().decode(bytes);
  const { train, val, splitIndex } = splitTrainVal(text, CONFIG.valFraction);
  const utf8Length = (s: string) => new TextEncoder().encode(s).length;
  const trainBytes = utf8Length(train);
  const valBytes = utf8Length(val);

  // Train once at the largest size. Smaller vocabularies are prefixes of the merge list (issue 102).
  const largest = Math.max(...CONFIG.vocabSizes);
  const t0 = performance.now();
  const full = trainBpe(train, {
    vocabSize: largest,
    specialTokens: CONFIG.specialTokens,
    minFrequency: CONFIG.minFrequency,
  });
  const trainSeconds = (performance.now() - t0) / 1000;
  if (full.vocabSize !== largest) {
    throw new Error(
      `Training stopped early at ${full.vocabSize} tokens; lower the largest vocab size`,
    );
  }

  const tokenizerFor = (V: number) => {
    const merges = full.merges.slice(0, V - 256 - CONFIG.specialTokens.length);
    const specialTokens = Object.fromEntries(
      CONFIG.specialTokens.map((s, i) => [s, 256 + merges.length + i]),
    );
    return new Tokenizer({ merges, specialTokens, pattern: full.pattern });
  };

  // Sanity check of the prefix shortcut against training the smallest size directly.
  const smallest = Math.min(...CONFIG.vocabSizes);
  const direct = trainBpe(train, { vocabSize: smallest, specialTokens: CONFIG.specialTokens });
  if (JSON.stringify(direct.merges) !== JSON.stringify(tokenizerFor(smallest).merges)) {
    throw new Error('Prefix shortcut does not match direct training');
  }

  const tokensPerStep = CONFIG.batch.batchSize * CONFIG.batch.seqLen;
  const rows = CONFIG.vocabSizes.map((V): Row => {
    const tok = tokenizerFor(V);
    const trainIds = tok.encode(train);
    const valIds = tok.encode(val);

    const trainCounts = new Map<number, number>();
    for (const id of trainIds) trainCounts.set(id, (trainCounts.get(id) ?? 0) + 1);
    const learnedIds = tok.merges.map((_, i) => 256 + i);
    const countOf = (id: number) => trainCounts.get(id) ?? 0;
    const unused = learnedIds.filter((id) => countOf(id) === 0).length;
    const rare = learnedIds.filter(
      (id) => countOf(id) > 0 && countOf(id) < CONFIG.rareThreshold,
    ).length;
    const valRareInTrain = valIds.filter((id) => countOf(id) < CONFIG.rareThreshold).length;

    const params = paramCount(V);
    return {
      vocabSize: V,
      merges: tok.merges.length,
      train: {
        tokens: trainIds.length,
        bytesPerToken: trainBytes / trainIds.length,
        stepsPerEpoch: trainIds.length / tokensPerStep,
      },
      val: { tokens: valIds.length, bytesPerToken: valBytes / valIds.length },
      learnedTokens: { unused, rare, total: learnedIds.length },
      valTokensRareInTrain: valRareInTrain / valIds.length,
      params: { ...params, embeddingShare: params.embedding / params.total },
      compute: {
        flopsPerToken: flopsPerToken(V),
        gflopPerEpoch: (trainIds.length * flopsPerToken(V)) / 1e9,
      },
      probes: Object.fromEntries(
        PROBES.map((p) => [p, tok.encode(p).map((id) => tok.tokenToString(id))]),
      ),
    };
  });

  const createdAt = new Date();
  const runId = createdAt.toISOString().slice(0, 19).replace(/:/g, '-');
  const outDir = join(ROOT, 'experiments', EXPERIMENT, runId);
  const manifest = {
    experiment: EXPERIMENT,
    runId,
    createdAt: createdAt.toISOString(),
    git: {
      sha: git('rev-parse', 'HEAD'),
      dirty: git('status', '--porcelain', '--untracked-files=no') !== '',
    },
    dataset: {
      file: relative(ROOT, DATA_FILE),
      sha256: createHash('sha256').update(bytes).digest('hex'),
      bytes: bytes.length,
      split: { valFraction: CONFIG.valFraction, splitIndex, trainBytes, valBytes },
    },
    config: { ...CONFIG, pattern: full.pattern === GPT2_PATTERN ? 'GPT-2' : full.pattern },
    probes: PROBES,
  };
  const results = { trainSeconds, rows };

  await writeFileAtomic(join(outDir, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
  await writeFileAtomic(join(outDir, 'results.json'), `${JSON.stringify(results, null, 2)}\n`);
  await writeFileAtomic(join(outDir, 'report.md'), report(manifest, rows, trainSeconds));
  console.log(report(manifest, rows, trainSeconds));
  console.log(`Wrote ${relative(ROOT, outDir)}/`);
}

function report(manifest: ReportInfo, rows: Row[], trainSeconds: number): string {
  const { dataset, git: g } = manifest;
  const head = (cols: string[]) => `| ${cols.join(' | ')} |\n|${cols.map(() => '---').join('|')}|`;
  const line = (cells: (string | number)[]) => `| ${cells.join(' | ')} |`;
  const T = CONFIG.rareThreshold;

  return `# Tokenizer comparison: ${manifest.runId}

- **Data:** \`${dataset.file}\` (${fmt(dataset.bytes)} bytes). Train: first ${pct(1 - dataset.split.valFraction)} (${fmt(dataset.split.trainBytes)} bytes); validation: the rest (${fmt(dataset.split.valBytes)} bytes), cut at a line boundary.
- **Tokenizers:** byte-level BPE, GPT-2 pre-tokenizer, \`${END_OF_TEXT}\` special token, trained on the train split only. One training run to ${fmt(Math.max(...CONFIG.vocabSizes))} (${trainSeconds.toFixed(1)} s); smaller sizes are prefixes of its merge list.
- **Code:** \`${g.sha.slice(0, 7)}\`${g.dirty ? ' (with uncommitted changes)' : ''}

## Compression

${head(['Vocab', 'Train tokens', 'Train bytes/token', 'Val tokens', 'Val bytes/token', 'Steps/epoch (16×128)'])}
${rows.map((r) => line([fmt(r.vocabSize), fmt(r.train.tokens), r.train.bytesPerToken.toFixed(2), fmt(r.val.tokens), r.val.bytesPerToken.toFixed(2), fmt(Math.round(r.train.stepsPerEpoch))])).join('\n')}

## Rare tokens

Learned tokens are the merges (ids ≥ 256). "Rare" means used 1–${T - 1} times when the train split is encoded.

${head(['Vocab', 'Learned tokens', 'Never used in train', 'Rare in train', `Val tokens that are rare/unused in train`])}
${rows.map((r) => line([fmt(r.vocabSize), fmt(r.learnedTokens.total), `${fmt(r.learnedTokens.unused)} (${pct(r.learnedTokens.unused / r.learnedTokens.total)})`, `${fmt(r.learnedTokens.rare)} (${pct(r.learnedTokens.rare / r.learnedTokens.total)})`, pct(r.valTokensRareInTrain)])).join('\n')}

## Model size and compute (spec model: d=128, 4 layers, d_ff=512, ctx 128)

${head(['Vocab', 'Token embedding params', 'Total params', 'Embedding share', 'Train FLOPs/token', 'GFLOP per epoch'])}
${rows.map((r) => line([fmt(r.vocabSize), fmt(r.params.embedding), fmt(r.params.total), pct(r.params.embeddingShare), `${(r.compute.flopsPerToken / 1e6).toFixed(2)} M`, fmt(Math.round(r.compute.gflopPerEpoch))])).join('\n')}

## Probe segmentations

Tokens separated by \`·\`; \`␣\` is a space, \`↵\` a newline.

${head(['Probe', ...rows.map((r) => fmt(r.vocabSize))])}
${PROBES.map((p) => line([`\`${visible(p)}\``, ...rows.map((r) => `\`${(r.probes[p] ?? []).map(visible).join('·')}\``)])).join('\n')}
`;
}

main().catch((e) => {
  console.error(`Error: ${(e as Error).message}`);
  process.exitCode = 1;
});
